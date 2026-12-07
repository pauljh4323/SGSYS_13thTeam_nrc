"""Read selected members of a large remote ZIP by HTTP range requests (exp/r2-ext z10, WHAM! noise).

wham_noise.zip is 18.2 GB (28,000 2-channel float32 clips). We keep a subset of about 20 h, so this reads the central
directory and then fetches only the chosen members, each in one exact byte-range request over keep-alive connections
(8 threads); each member is inflated and its size and CRC-32 are checked against the central directory.
Stdlib only (urllib). The archive is untrusted: member names are checked to stay inside the target directory.

  python -I scripts/gen/remote_zip.py list <url> <out.csv>                 name, size, compressed size, method, CRC
  python -I scripts/gen/remote_zip.py fetch <url> <names.txt> <out_dir>    extract the listed members (skips done ones)
exp/r2-final (CochlScene, an Info-ZIP *split* archive <base>.z01 .. .zNN + <base>.zip, which zipfile refuses):
  python -I scripts/gen/remote_zip.py list-split <url of .zip> <n_parts> <out.csv>
  python -I scripts/gen/remote_zip.py fetch-split <url of .zip> <n_parts> <names.txt> <out_dir>
The central directory is parsed here (EOCD / zip64 EOCD; disk n = <base>.z{n+1:02d}, the last disk = <base>.zip);
each member is read by range from its start disk and continues into the next part if it crosses a part boundary.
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
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}",
                                                           "User-Agent": "range-reader/1.0"})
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
                # generic client name: Zenodo answers 403 to requests without a User-Agent
                self.c.request("GET", self.path, headers={"Range": f"bytes={start}-{end - 1}",
                                                          "User-Agent": "range-reader/1.0"})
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


# ---------------------------------------------------------------- split archives (exp/r2-final, CochlScene)
class SplitArchive:
    """Info-ZIP split archive over HTTP: parts <base>.z01 .. <base>.z{n-1:02d} + <base>.zip (= the last disk)."""

    def __init__(self, zip_url: str, n_parts: int):
        if not zip_url.endswith(".zip"):
            raise ValueError("give the URL of the last part (.zip)")
        base = zip_url[:-4]
        self.urls = [f"{base}.z{k + 1:02d}" for k in range(n_parts - 1)] + [zip_url]
        self.sizes = []
        for u in self.urls:
            with urllib.request.urlopen(urllib.request.Request(u, method="HEAD"), timeout=60) as r:
                self.sizes.append(int(r.headers["Content-Length"]))
        self.local = threading.local()

    def _conn(self, k: int) -> Conn:
        if not hasattr(self.local, "conns"):
            self.local.conns = {}
        if k not in self.local.conns:
            self.local.conns[k] = Conn(self.urls[k])
        return self.local.conns[k]

    def read(self, disk: int, off: int, n: int) -> bytes:
        """n bytes from (disk, offset), continuing into the following parts."""
        out = b""
        while n > 0:
            if disk >= len(self.urls):
                raise IOError("read past the last part")
            take = min(n, self.sizes[disk] - off)
            if take > 0:
                out += self._conn(disk).get(off, off + take)
                n -= take
            disk, off = disk + 1, 0
        return out

    def central_directory(self) -> list[dict]:
        last = len(self.urls) - 1
        tail_n = min(self.sizes[last], (1 << 16) + 22 + 20 + 56)
        tail = self.read(last, self.sizes[last] - tail_n, tail_n)
        e = tail.rfind(b"PK\x05\x06")
        if e < 0:
            raise IOError("no end-of-central-directory record")
        _, disk_no, cd_disk, _, n_ent, cd_size, cd_off, _ = struct.unpack("<4s4H2LH", tail[e:e + 22])
        if 0xFFFF in (disk_no, cd_disk, n_ent) or 0xFFFFFFFF in (cd_size, cd_off):
            loc = tail.rfind(b"PK\x06\x07", 0, e)
            if loc < 0:
                raise IOError("zip64 EOCD locator missing")
            _, e64_disk, e64_off, _ = struct.unpack("<4sLQL", tail[loc:loc + 20])
            rec = self.read(e64_disk, e64_off, 56)
            sig, _, _, _, disk_no, cd_disk, _, n_ent, cd_size, cd_off = struct.unpack("<4sQ2H2L4Q", rec)
            if sig != b"PK\x06\x06":
                raise IOError("bad zip64 EOCD record")
        if disk_no != last:
            raise IOError(f"EOCD says {disk_no + 1} disks, {len(self.urls)} parts given")
        cd = self.read(cd_disk, cd_off, cd_size)
        out, p = [], 0
        for _ in range(n_ent):
            (sig, _, _, _, _, flags, method, _, _, crc, csize, usize, nl, xl, cl, dstart, _, _,
             hoff) = struct.unpack("<4s4B4HL2L5H2L", cd[p:p + 46])
            if sig != b"PK\x01\x02":
                raise IOError(f"bad central directory entry at {p}")
            name = cd[p + 46:p + 46 + nl].decode("utf-8" if flags & 0x800 else "cp437")
            extra = cd[p + 46 + nl:p + 46 + nl + xl]
            q = 0
            while q + 4 <= len(extra):  # zip64 extended information (0x0001): only the fields that overflowed
                hid, hlen = struct.unpack("<2H", extra[q:q + 4])
                if hid == 1:
                    vals, r = extra[q + 4:q + 4 + hlen], 0
                    if usize == 0xFFFFFFFF:
                        usize, r = struct.unpack("<Q", vals[r:r + 8])[0], r + 8
                    if csize == 0xFFFFFFFF:
                        csize, r = struct.unpack("<Q", vals[r:r + 8])[0], r + 8
                    if hoff == 0xFFFFFFFF:
                        hoff, r = struct.unpack("<Q", vals[r:r + 8])[0], r + 8
                    if dstart == 0xFFFF:
                        dstart = struct.unpack("<L", vals[r:r + 4])[0]
                q += 4 + hlen
            out.append({"name": name, "file_size": usize, "compress_size": csize, "compress_type": method,
                        "crc": crc, "disk": dstart, "offset": hoff})
            p += 46 + nl + xl + cl
        return out

    def extract(self, m: dict) -> bytes:
        # one range request for header + name + LOCAL_SLACK + data (a second one only if the local extra is longer)
        want = 30 + len(m["name"].encode("utf-8")) + LOCAL_SLACK + m["compress_size"]
        raw = self.read(m["disk"], m["offset"], want)
        sig, n_name, n_extra = struct.unpack("<4s22xHH", raw[:30])
        if sig != b"PK\x03\x04":
            raise IOError(f"{m['name']}: bad local header")
        d0 = 30 + n_name + n_extra  # data may continue in the next part (read() follows the parts)
        if d0 + m["compress_size"] > len(raw):
            raw = self.read(m["disk"], m["offset"], d0 + m["compress_size"])
        comp = raw[d0:d0 + m["compress_size"]]
        if m["compress_type"] == zipfile.ZIP_STORED:
            data = comp
        elif m["compress_type"] == zipfile.ZIP_DEFLATED:
            data = zlib.decompressobj(-15).decompress(comp)
        else:
            raise IOError(f"{m['name']}: compression {m['compress_type']}")
        if len(data) != m["file_size"] or (zlib.crc32(data) & 0xFFFFFFFF) != m["crc"]:
            raise IOError(f"{m['name']}: size/CRC mismatch")
        return data


def cmd_list_split(url: str, n_parts: str, out_csv: str) -> int:
    a = SplitArchive(url, int(n_parts))
    ms = a.central_directory()
    with open(out_csv, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["name", "file_size", "compress_size", "compress_type", "crc", "disk", "offset"])
        for m in ms:
            w.writerow([m["name"], m["file_size"], m["compress_size"], m["compress_type"], f"{m['crc']:08x}",
                        m["disk"], m["offset"]])
    print(f"{url}: {len(a.urls)} parts, {sum(a.sizes)} B, {len(ms)} members -> {out_csv}")
    return 0


def cmd_fetch_split(url: str, n_parts: str, names_txt: str, out_dir: str, workers: int = 8) -> int:
    names = [ln.strip() for ln in Path(names_txt).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = Path(out_dir).resolve()
    a = SplitArchive(url, int(n_parts))
    by_name = {m["name"]: m for m in a.central_directory()}
    todo = []
    for n in names:
        m = by_name[n]
        dst = (out / safe_rel(n)).resolve()
        if out not in dst.parents:
            raise ValueError(f"member escapes target: {n}")
        if not (dst.is_file() and dst.stat().st_size == m["file_size"]):
            todo.append((m, dst))
    todo.sort(key=lambda t: (t[0]["disk"], t[0]["offset"]))
    print(f"{len(names) - len(todo)} of {len(names)} already present; fetching {len(todo)} with {workers} "
          f"connections", flush=True)
    lock, stats, t0 = threading.Lock(), {"n": 0, "b": 0}, time.time()

    def job(t):
        m, dst = t
        data = a.extract(m)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        with lock:
            stats["n"] += 1
            stats["b"] += m["compress_size"]
            if stats["n"] % 250 == 0:
                el = time.time() - t0
                print(f"  {stats['n']}/{len(todo)} members, {stats['b'] / 1e9:.2f} GB, {el:.0f} s, "
                      f"{stats['b'] / 1e6 / max(el, 1e-9):.1f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(job, todo):
            pass
    print(f"fetched {stats['n']} new members of {len(names)} into {out}; {stats['b'] / 1e9:.3f} GB compressed, "
          f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["list"] and len(a) == 3:
        raise SystemExit(cmd_list(a[1], a[2]))
    # optional last argument for fetch / fetch-split: number of connections (default 8; fewer if the host rate-limits)
    if a[:1] == ["fetch"] and len(a) in (4, 5):
        raise SystemExit(cmd_fetch(a[1], a[2], a[3], *(int(x) for x in a[4:])))
    if a[:1] == ["list-split"] and len(a) == 4:
        raise SystemExit(cmd_list_split(a[1], a[2], a[3]))
    if a[:1] == ["fetch-split"] and len(a) in (5, 6):
        raise SystemExit(cmd_fetch_split(a[1], a[2], a[3], a[4], *(int(x) for x in a[5:])))
    raise SystemExit(__doc__)
