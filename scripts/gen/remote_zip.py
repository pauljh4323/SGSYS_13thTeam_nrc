"""Read selected members of a large remote ZIP by HTTP range requests (exp/r2-ext z10, WHAM! noise).

wham_noise.zip is 18.2 GB (28,000 2-channel float32 clips). We keep a subset of about 20 h, so this reads the central
directory and then fetches only the chosen members, each in one exact byte-range request over keep-alive connections
(8 threads); each member is inflated and its size and CRC-32 are checked against the central directory.
Stdlib only (urllib). The archive is untrusted: member names are checked to stay inside the target directory.

  python -I scripts/gen/remote_zip.py list <url> <out.csv>                 name, size, compressed size, method, CRC
  python -I scripts/gen/remote_zip.py fetch <url> <names.txt> <out_dir>    extract the listed members (skips done ones)
"""
from __future__ import annotations

import csv
import http.client
import io
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

BLOCK = 1 << 20  # read-ahead block


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a one-block read-ahead cache."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.etag = r.headers.get("ETag", "")
        self._cache_start, self._cache = -1, b""
        self.bytes_fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, start: int, end: int) -> bytes:  # [start, end)
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start:
                    raise IOError(f"short read {len(data)} != {end - start}")
                self.bytes_fetched += len(data)
                return data
            except Exception as e:  # noqa: BLE001 - network retry
                if attempt == 5:
                    raise
                print(f"  range retry {attempt + 1}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise AssertionError

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        cs, ce = self._cache_start, self._cache_start + len(self._cache)
        if cs <= self.pos and self.pos + n <= ce:
            out = self._cache[self.pos - cs:self.pos - cs + n]
        elif n >= BLOCK:
            out = self._get(self.pos, self.pos + n)
        else:
            end = min(self.size, self.pos + BLOCK)
            self._cache_start, self._cache = self.pos, self._get(self.pos, end)
            out = self._cache[:n]
        self.pos += len(out)
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def safe_rel(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or ":" in name:
        raise ValueError(f"unsafe archive member: {name}")
    return p


def cmd_list(url: str, out_csv: str) -> int:
    f = HTTPRangeFile(url)
    zf = zipfile.ZipFile(f)
    infos = zf.infolist()
    with open(out_csv, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["name", "file_size", "compress_size", "compress_type", "crc"])
        for i in infos:
            w.writerow([i.filename, i.file_size, i.compress_size, i.compress_type, f"{i.CRC:08x}"])
    print(f"{url}: {f.size} B, etag {f.etag}, {len(infos)} members, fetched {f.bytes_fetched} B -> {out_csv}")
    return 0


LOCAL_SLACK = 4096  # bytes fetched beyond the 30-byte local header + name for the local extra field


class Conn:
    """One keep-alive HTTPS connection (per worker thread) for exact byte ranges."""

    def __init__(self, url: str):
        u = urllib.parse.urlsplit(url)
        self.host, self.path, self.c = u.netloc, u.path, None

    def get(self, start: int, end: int) -> bytes:  # [start, end)
        for attempt in range(6):
            try:
                if self.c is None:
                    self.c = http.client.HTTPSConnection(self.host, timeout=120)
                self.c.request("GET", self.path, headers={"Range": f"bytes={start}-{end - 1}"})
                r = self.c.getresponse()
                data = r.read()
                if r.status != 206 or len(data) != end - start:
                    raise IOError(f"HTTP {r.status}, {len(data)} of {end - start} B")
                return data
            except Exception as e:  # noqa: BLE001 - network retry
                if self.c is not None:
                    self.c.close()
                self.c = None
                if attempt == 5:
                    raise
                print(f"  range retry {attempt + 1}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise AssertionError


def extract_member(conn: Conn, info: zipfile.ZipInfo, size: int) -> bytes:
    """Fetch one member's local header + data in one range request; inflate and check size and CRC-32."""
    start = info.header_offset
    end = min(size, start + 30 + len(info.orig_filename.encode("utf-8")) + LOCAL_SLACK + info.compress_size)
    raw = conn.get(start, end)
    sig, n_name, n_extra = struct.unpack("<4s22xHH", raw[:30])
    if sig != b"PK\x03\x04":
        raise IOError(f"{info.filename}: bad local header")
    d0 = 30 + n_name + n_extra
    if d0 + info.compress_size > len(raw):
        raw += conn.get(start + len(raw), start + d0 + info.compress_size)
    comp = raw[d0:d0 + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = comp
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompressobj(-15).decompress(comp)
    else:
        raise IOError(f"{info.filename}: compression {info.compress_type}")
    if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
        raise IOError(f"{info.filename}: size/CRC mismatch")
    return data


def cmd_fetch(url: str, names_txt: str, out_dir: str, workers: int = 8) -> int:
    names = [ln.strip() for ln in Path(names_txt).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = Path(out_dir).resolve()
    f = HTTPRangeFile(url)
    zf = zipfile.ZipFile(f)  # central directory only
    by_name = {i.filename: i for i in zf.infolist()}
    todo = []
    for n in names:
        info = by_name[n]
        dst = (out / safe_rel(n)).resolve()
        if out not in dst.parents:
            raise ValueError(f"member escapes target: {n}")
        if not (dst.is_file() and dst.stat().st_size == info.file_size):
            todo.append((info, dst))
    todo.sort(key=lambda t: t[0].header_offset)
    print(f"{len(names) - len(todo)} of {len(names)} already present; fetching {len(todo)} with {workers} "
          f"connections", flush=True)
    local = threading.local()
    lock, stats, t0 = threading.Lock(), {"n": 0, "b": 0}, time.time()

    def job(t):
        info, dst = t
        if not hasattr(local, "conn"):
            local.conn = Conn(url)
        data = extract_member(local.conn, info, f.size)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        with lock:
            stats["n"] += 1
            stats["b"] += info.compress_size
            if stats["n"] % 250 == 0:
                el = time.time() - t0
                print(f"  {stats['n']}/{len(todo)} members, {stats['b'] / 1e9:.2f} GB, {el:.0f} s, "
                      f"{stats['b'] / 1e6 / max(el, 1e-9):.1f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(job, todo):
            pass
    print(f"fetched {stats['n']} new members of {len(names)} into {out}; {stats['b'] / 1e9:.3f} GB compressed, "
          f"{time.time() - t0:.0f} s, etag {f.etag}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["list"] and len(a) == 3:
        raise SystemExit(cmd_list(a[1], a[2]))
    if a[:1] == ["fetch"] and len(a) == 4:
        raise SystemExit(cmd_fetch(a[1], a[2], a[3]))
    raise SystemExit(__doc__)
