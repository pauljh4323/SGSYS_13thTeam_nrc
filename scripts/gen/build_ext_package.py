"""Build the ext_mix Drive package data_ext/pkg/nrc_ext_z6 (exp/r2-ext, gru_v8p2z6a/b).

Expects <pkg>/librispeech from scripts/gen/prepare_librispeech.py, then adds
  <pkg>/noise_pool/   int16 shards + index.csv of the external noise **train_pool only**
                      (splits/gen/{demand,esc50,musan}_train_pool.txt; excluded.txt removed; noiselib.active_noise
                      applied, nearly silent clips dropped; status per file in index.csv)
  <pkg>/gen/          copies of data/gen/gen_unseen_dev and data/gen/gen_multi_dev (selection sets)
  <pkg>/MANIFEST.json SHA-256 and size of every file, split-list hashes, builder git hash, totals
The noise list is checked with nrc.data.extpool.check_noise_rels (no gen_dev / gen_test / excluded file) before
anything is written, and the written index is checked again. Run: python -I scripts/gen/build_ext_package.py
--verify only re-hashes an existing package against its MANIFEST.json.

exp/r2-ext z10: python -I scripts/gen/build_ext_package.py --name nrc_ext_z10 --corpora all
    --dev-sets gen_unseen_dev gen_multi_dev gen_unseen2_dev --libri-from data_ext/pkg/nrc_ext_z6
copies z6's librispeech/ byte-identical (hash-checked against z6's MANIFEST.json), rebuilds noise_pool/ over the six
corpora' train_pool (deterministic: the DEMAND / ESC-50 / MUSAN rows equal z6's), and refuses if the z10 corpora's
noise would exceed NEW_NOISE_MAX_GB.

exp/r2-final z12: python -I scripts/gen/build_ext_package.py --name nrc_ext_z12 --corpora all
    --dev-sets gen_unseen_dev gen_multi_dev gen_unseen2_dev gen_unseen3_dev --libri-from data_ext/pkg/nrc_ext_z10
    --same-rows-as data_ext/pkg/nrc_ext_z10
--corpora all = the eight corpora (z10's six + CochlScene + TAU; z10 = the six). The z12 rows are appended after the
z10 rows, and --same-rows-as asserts that every row of the given package's noise index is in the new index at the same
position with sample-identical audio. Noise budgets per corpus group: NOISE_MAX_GB.

exp/r2-final z12b: python -I scripts/gen/build_ext_package.py --name nrc_dev_z12 --dev-only --dev-sets gen_unseen3_dev
writes only gen/gen_unseen3_dev + MANIFEST.json (~62 MB); on Colab gru_v8p2z12b uses nrc_ext_z10 + nrc_dev_z12.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from noiselib import EXT, REPO, SR, active_noise, read_noise  # noqa: E402

from nrc.data.extpool import (CORPORA, EXCLUDED_LISTS, SHARD_SAMPLES, SPLITS_DIR, ExtPool,  # noqa: E402
                               check_noise_rels, split_sets)

PKG = EXT / "pkg" / "nrc_ext_z6"
DEV_SETS = ("gen_unseen_dev", "gen_multi_dev")
OLD_CORPORA = ("demand", "esc50", "musan")
Z10_CORPORA = ("wham", "us8k", "fsd50k")
Z12_CORPORA = ("cochl", "tau")
CORPORA_SETS = {"old": OLD_CORPORA, "z10": OLD_CORPORA + Z10_CORPORA, "all": CORPORA}
NOISE_MAX_GB = {Z10_CORPORA: 4.0, Z12_CORPORA: 3.0}  # noise_pool int16 bytes per corpus group (after activity trim)


MIN_FREE_GB = 1.5  # stop cleanly (no index, no MANIFEST) when free physical memory drops below this


class LowMemory(RuntimeError):
    pass


def free_memory_gb() -> float:
    """Available physical memory (Windows: GlobalMemoryStatusEx.ullAvailPhys; Linux: MemAvailable)."""
    if sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            raise OSError("GlobalMemoryStatusEx failed")
        return ms.ullAvailPhys / 1e9
    with open("/proc/meminfo", encoding="ascii") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) * 1024 / 1e9
    raise OSError("MemAvailable not in /proc/meminfo")


def check_memory(where: str, min_gb: float) -> None:
    gb = free_memory_gb()
    print(f"[mem] {where}: {gb:.2f} GB free", flush=True)
    if gb < min_gb:
        raise LowMemory(f"{where}: only {gb:.2f} GB free (< {min_gb} GB)")


class StreamShardWriter:
    """ShardWriter with the same shard boundaries and byte-identical .npy files, but streamed: each array goes straight
    to shard_XXX.npy.part on disk; on roll-over the .npy header is written and the .part data copied after it in 4 MiB
    chunks. Memory use is one input file, never a shard (ShardWriter buffers up to 256 MiB and concatenates)."""

    def __init__(self, out_dir: Path, fields: list[str], shard_samples: int = SHARD_SAMPLES):
        self.dir, self.fields, self.cap = Path(out_dir), list(fields), int(shard_samples)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows, self.fill, self.shard, self.part = [], 0, 0, None

    def add(self, x: np.ndarray, **meta) -> None:
        x = np.asarray(x)
        if x.dtype != np.int16 or x.ndim != 1:
            raise ValueError("StreamShardWriter takes 1-D int16 arrays")
        if self.fill and self.fill + x.size > self.cap:
            self._flush()
        if self.part is None:
            self.part = open(self.dir / f"shard_{self.shard:03d}.npy.part", "wb")
        self.rows.append({**meta, "shard": self.shard, "offset": self.fill, "length": x.size})
        self.part.write(x.astype("<i2", copy=False).tobytes())
        self.fill += x.size

    def _flush(self) -> None:
        if self.part is None:
            return
        self.part.close()
        part = self.dir / f"shard_{self.shard:03d}.npy.part"
        hdr = {"descr": np.dtype("<i2").str, "fortran_order": False, "shape": (self.fill,)}
        with open(self.dir / f"shard_{self.shard:03d}.npy", "wb") as out, open(part, "rb") as src:
            np.lib.format.write_array_header_1_0(out, hdr)
            shutil.copyfileobj(src, out, 1 << 22)
        part.unlink()
        self.shard, self.fill, self.part = self.shard + 1, 0, None

    def abort(self) -> None:
        if self.part is not None:
            self.part.close()
            (self.dir / f"shard_{self.shard:03d}.npy.part").unlink()
            self.part = None

    def close(self) -> list[dict]:
        self._flush()
        cols = self.fields + ["shard", "offset", "length"]
        with open(self.dir / "index.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(self.rows)
        return self.rows


class RowReader:
    """Read single rows of a ShardWriter directory with seek + fromfile (no memory map, no whole shard)."""

    def __init__(self, d: Path):
        self.dir = Path(d)
        with open(self.dir / "index.csv", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))
        self.fh, self.data0 = {}, {}

    def __len__(self) -> int:
        return len(self.rows)

    def get(self, k: int) -> np.ndarray:
        r = self.rows[k]
        s = int(r["shard"])
        if s not in self.fh:
            f = open(self.dir / f"shard_{s:03d}.npy", "rb")
            ver = np.lib.format.read_magic(f)
            rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = rd(f)
            assert dtype == np.dtype("<i2") and len(shape) == 1 and not fortran, (s, shape, dtype)
            self.fh[s], self.data0[s] = f, f.tell()
        f = self.fh[s]
        f.seek(self.data0[s] + 2 * int(r["offset"]))
        x = np.fromfile(f, dtype="<i2", count=int(r["length"]))
        assert x.size == int(r["length"]), f"{self.dir} row {k}: short read"
        return x

    def close(self) -> None:
        for f in self.fh.values():
            f.close()
        self.fh.clear()


def same_rows(new_dir: Path, ref_dir: Path) -> int:
    """Assert every row of ref_dir's noise index sits at the same position of new_dir's, with identical samples
    (row by row from disk)."""
    a, b = RowReader(new_dir), RowReader(ref_dir)
    try:
        assert len(a) >= len(b), (len(a), len(b))
        for k in range(len(b)):
            ra, rb = a.rows[k], b.rows[k]
            assert (ra["corpus"], ra["rel"], ra["status"], ra["orig_len"]) == \
                   (rb["corpus"], rb["rel"], rb["status"], rb["orig_len"]), (k, ra, rb)
            assert np.array_equal(a.get(k), b.get(k)), f"row {k} ({rb['rel']}): samples differ"
    finally:
        a.close()
        b.close()
    return len(b)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)


def verify(pkg: Path) -> int:
    man = json.loads((pkg / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = [rel for rel, (h, n) in man["files"].items()
           if not (pkg / rel).is_file() or (pkg / rel).stat().st_size != n or sha256(pkg / rel) != h]
    print(f"verify {pkg}: {len(man['files'])} files, {man['total_bytes'] / 1e9:.3f} GB, {len(bad)} bad")
    return 1 if bad else 0


def dev_only(pkg: Path, name: str, dev_sets: list[str]) -> int:
    """Selection sets only (exp/r2-final: nrc_dev_z12 = gen_unseen3_dev, next to nrc_ext_z10 for gru_v8p2z12b)."""
    if pkg.exists():
        shutil.rmtree(pkg)
    for s in dev_sets:
        shutil.copytree(REPO / "data" / "gen" / s, pkg / "gen" / s)
    files = {p.relative_to(pkg).as_posix(): [sha256(p), p.stat().st_size]
             for p in sorted(pkg.rglob("*")) if p.is_file()}
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    man = {"package": name, "builder_git": git, "dev_sets": list(dev_sets),
           "total_bytes": sum(n for _, n in files.values()), "files": files}
    (pkg / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print(f"dev package {pkg}: {', '.join(dev_sets)}; {len(files)} files, {man['total_bytes'] / 1e6:.1f} MB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", default=None, help="package dir (default data_ext/pkg/<name>)")
    ap.add_argument("--name", default="nrc_ext_z6")
    ap.add_argument("--corpora", choices=tuple(CORPORA_SETS), default="old")
    ap.add_argument("--dev-sets", nargs="+", default=list(DEV_SETS))
    ap.add_argument("--libri-from", default=None, help="copy librispeech/ from this package (hash-checked)")
    ap.add_argument("--same-rows-as", default=None, help="assert this package's noise rows are kept unchanged")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dev-only", action="store_true", help="only gen/<dev sets> + MANIFEST.json (no pools)")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB,
                    help="stop cleanly (exit 3) when free physical memory is below this between stages")
    args = ap.parse_args(argv)
    pkg = Path(args.pkg) if args.pkg else EXT / "pkg" / args.name
    if args.verify:
        return verify(pkg)
    if args.dev_only:
        return dev_only(pkg, args.name, args.dev_sets)
    corpora = CORPORA_SETS[args.corpora]
    if (pkg / "MANIFEST.json").exists():  # a package being rebuilt is never left with a stale MANIFEST
        (pkg / "MANIFEST.json").unlink()
    try:
        check_memory("start", args.min_free_gb)
    except LowMemory as e:
        print(f"STOPPED (low memory): {e}", flush=True)
        return 3
    if args.libri_from:
        src = Path(args.libri_from)
        src_man = json.loads((src / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
        if (pkg / "librispeech").exists():
            shutil.rmtree(pkg / "librispeech")
        shutil.copytree(src / "librispeech", pkg / "librispeech")
        lib = {rel: v for rel, v in src_man.items() if rel.startswith("librispeech/")}
        got = {q.relative_to(pkg).as_posix() for q in (pkg / "librispeech").rglob("*") if q.is_file()}
        assert got == set(lib), "librispeech copy: file set differs from the source MANIFEST"
        bad = [rel for rel, (h, n) in lib.items() if sha256(pkg / rel) != h or (pkg / rel).stat().st_size != n]
        assert not bad, f"librispeech copy: {len(bad)} files differ from the source MANIFEST"
        print(f"librispeech copied from {src}: {len(lib)} files, hashes equal to its MANIFEST", flush=True)
    if not (pkg / "librispeech" / "index.csv").is_file():
        raise FileNotFoundError("run scripts/gen/prepare_librispeech.py first")

    # noise train_pool
    excluded = set()
    for name in EXCLUDED_LISTS:
        if (SPLITS_DIR / name).is_file():
            excluded |= {ln.strip() for ln in (SPLITS_DIR / name).read_text(encoding="utf-8").splitlines()
                         if ln.strip()}
    by_corpus = {}
    for c in corpora:
        lst = [ln.strip() for ln in (SPLITS_DIR / f"{c}_train_pool.txt").read_text(encoding="utf-8").splitlines()
               if ln.strip()]
        by_corpus[c] = [r for r in lst if r not in excluded]
    rels = [r for c in corpora for r in by_corpus[c]]
    check_noise_rels(rels)
    nd = pkg / "noise_pool"
    if nd.exists():
        shutil.rmtree(nd)
    # streamed file by file (one noise file in memory at a time); free memory checked before every corpus and every
    # later stage; below --min-free-gb the build stops cleanly: open .part shard removed, no index.csv, no MANIFEST.json
    wr = StreamShardWriter(nd, ["corpus", "rel", "status", "orig_len"])
    status = Counter()
    try:
        for c in corpora:
            check_memory(f"before {c} ({len(by_corpus[c])} files)", args.min_free_gb)
            for rel in by_corpus[c]:
                x = read_noise(rel)
                y, st = active_noise(x)
                status[(rel.split("/")[0], st)] += 1
                if y is not None:
                    wr.add(to_int16(y), corpus=rel.split("/")[0], rel=rel, status=st, orig_len=x.size)
                del x, y
            print(f"noise {c}: {sum(v for (cc, _), v in status.items() if cc == c)} files read, "
                  f"{len(wr.rows)} rows so far, shard {wr.shard}", flush=True)
        rows = wr.close()
        for group, cap in NOISE_MAX_GB.items():
            gb = sum(2 * r["length"] for r in rows if r["corpus"] in group) / 1e9
            if gb > cap:
                raise RuntimeError(f"{'/'.join(group)} noise {gb:.2f} GB > {cap} GB: reduce the selected hours")
        if args.same_rows_as:
            check_memory("before --same-rows-as", args.min_free_gb)
            n_same = same_rows(nd, Path(args.same_rows_as) / "noise_pool")
            print(f"noise rows: the {n_same} rows of {args.same_rows_as} are unchanged (same position, same samples)",
                  flush=True)

        # dev sets
        check_memory("before dev sets", args.min_free_gb)
        gd = pkg / "gen"
        if gd.exists():
            shutil.rmtree(gd)
        for s in args.dev_sets:
            shutil.copytree(REPO / "data" / "gen" / s, gd / s)
        check_memory("before index check + MANIFEST", args.min_free_gb)
    except LowMemory as e:
        wr.abort()
        print(f"STOPPED (low memory): {e}. {pkg} is incomplete (no MANIFEST.json); free memory, delete it and rerun.",
              flush=True)
        return 3

    pool = ExtPool(pkg)  # re-checks the written noise index against the split lists
    allowed, forbidden = split_sets()
    assert not ({r["rel"] for r in pool.noise.rows} & forbidden)

    files = {}
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files[p.relative_to(pkg).as_posix()] = [sha256(p), p.stat().st_size]
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    noise_s = {c: round(sum(r["length"] for r in rows if r["corpus"] == c) / SR / 3600, 3) for c in corpora}
    groups = {k: sum(v for (_, kk), v in status.items() if kk == k) for k in ("kept", "trimmed", "silent")}
    man = {
        "package": args.name, "builder_git": git, "corpora": list(corpora), "dev_sets": list(args.dev_sets),
        "split_lists_sha256": {p.name: sha256(p) for p in sorted(SPLITS_DIR.glob("*.txt"))},
        "noise_files": len(rows), "noise_hours": noise_s, "noise_status": groups,
        "noise_per_corpus": {c: sum(1 for r in rows if r["corpus"] == c) for c in corpora},
        "librispeech": pool.summary(),
        "total_bytes": sum(n for _, n in files.values()), "files": files,
    }
    (pkg / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    size = {d: sum(n for rel, (_, n) in files.items() if rel.startswith(d + "/")) for d in ("librispeech", "noise_pool",
                                                                                         "gen")}
    text = (f"package {pkg}\n{pool.summary()}\nnoise status {groups}; per corpus {man['noise_per_corpus']}\n"
            f"sizes (GB): " + ", ".join(f"{k} {v / 1e9:.3f}" for k, v in size.items())
            + f"; total {man['total_bytes'] / 1e9:.3f} GB ({man['total_bytes'] / 2**30:.3f} GiB), {len(files)} files")
    log_name = "r2_ext_package.txt" if args.name == "nrc_ext_z6" else f"r2_ext_package_{args.name.split('_')[-1]}.txt"
    (REPO / "logs" / log_name).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
