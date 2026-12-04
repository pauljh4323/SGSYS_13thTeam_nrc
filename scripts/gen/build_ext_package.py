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

from nrc.data.extpool import (CORPORA, EXCLUDED_LISTS, SPLITS_DIR, ExtPool, ShardStore, ShardWriter,  # noqa: E402
                               check_noise_rels, split_sets)

PKG = EXT / "pkg" / "nrc_ext_z6"
DEV_SETS = ("gen_unseen_dev", "gen_multi_dev")
OLD_CORPORA = ("demand", "esc50", "musan")
Z10_CORPORA = ("wham", "us8k", "fsd50k")
Z12_CORPORA = ("cochl", "tau")
CORPORA_SETS = {"old": OLD_CORPORA, "z10": OLD_CORPORA + Z10_CORPORA, "all": CORPORA}
NOISE_MAX_GB = {Z10_CORPORA: 4.0, Z12_CORPORA: 3.0}  # noise_pool int16 bytes per corpus group (after activity trim)


def same_rows(new_dir: Path, ref_dir: Path) -> int:
    """Assert every row of ref_dir's noise index sits at the same position of new_dir's, with identical samples."""
    a, b = ShardStore(new_dir), ShardStore(ref_dir)
    assert len(a) >= len(b), (len(a), len(b))
    for k in range(len(b)):
        ra, rb = a.rows[k], b.rows[k]
        assert (ra["corpus"], ra["rel"], ra["status"], ra["orig_len"]) == \
               (rb["corpus"], rb["rel"], rb["status"], rb["orig_len"]), (k, ra, rb)
        assert np.array_equal(a.get(k), b.get(k)), f"row {k} ({rb['rel']}): samples differ"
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
    args = ap.parse_args(argv)
    pkg = Path(args.pkg) if args.pkg else EXT / "pkg" / args.name
    if args.verify:
        return verify(pkg)
    if args.dev_only:
        return dev_only(pkg, args.name, args.dev_sets)
    corpora = CORPORA_SETS[args.corpora]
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
    rels = []
    for c in corpora:
        lst = [ln.strip() for ln in (SPLITS_DIR / f"{c}_train_pool.txt").read_text(encoding="utf-8").splitlines()
               if ln.strip()]
        rels += [r for r in lst if r not in excluded]
    check_noise_rels(rels)
    nd = pkg / "noise_pool"
    if nd.exists():
        shutil.rmtree(nd)
    wr = ShardWriter(nd, ["corpus", "rel", "status", "orig_len"])
    status = Counter()
    for rel in rels:
        x = read_noise(rel)
        y, st = active_noise(x)
        status[(rel.split("/")[0], st)] += 1
        if y is None:
            continue
        wr.add(to_int16(y), corpus=rel.split("/")[0], rel=rel, status=st, orig_len=x.size)
    rows = wr.close()
    for group, cap in NOISE_MAX_GB.items():
        gb = sum(2 * r["length"] for r in rows if r["corpus"] in group) / 1e9
        if gb > cap:
            raise RuntimeError(f"{'/'.join(group)} noise {gb:.2f} GB > {cap} GB: reduce the selected hours")
    if args.same_rows_as:
        n_same = same_rows(nd, Path(args.same_rows_as) / "noise_pool")
        print(f"noise rows: the {n_same} rows of {args.same_rows_as} are unchanged (same position, same samples)",
              flush=True)

    # dev sets
    gd = pkg / "gen"
    if gd.exists():
        shutil.rmtree(gd)
    for s in args.dev_sets:
        if (gd / s).exists():
            shutil.rmtree(gd / s)
        shutil.copytree(REPO / "data" / "gen" / s, gd / s)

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
