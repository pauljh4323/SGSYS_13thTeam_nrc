"""Leakage + stream test for the z12 ext_mix pool (exp/r2-final): the loader must refuse any gen_dev / gen_test /
excluded noise of all eight corpora, and gru_v8p2z12b must draw exactly z11a's data from the larger package.

1. The real package (default data_ext/pkg/nrc_ext_z12) loads through ExtPool with corpora = all eight; every noise rel
   is in a train_pool list.
2. For every corpus, one train_pool, one gen_dev and one gen_test rel, plus the first rel of each excluded list, are each
   put into a tiny temporary package (1 LibriSpeech row + 1 noise row, synthetic int16); ExtPool must raise
   AssertionError for every rel except the train_pool ones, which must load.
3. Batch stream: RemixData with the gru_v8p2z12b recipe (ext_mix.corpora = the six z10 corpora, seed 20) gives the
   same first --batches batches from nrc_ext_z12 as from nrc_ext_z10 (bit-identical clean and noisy).
Run: python -I scripts/gen/z12_leak_test.py [--pkg data_ext/pkg/nrc_ext_z12] [--ref data_ext/pkg/nrc_ext_z10]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(Path(__file__).resolve().parent)]
from nrc.data.extpool import CORPORA, EXCLUDED_LISTS, REPO_ROOT, SPLITS_DIR, ExtPool  # noqa: E402
from z10_leak_test import first, tiny_package  # noqa: E402


def stream(pkg: str, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from _common import load_config
    from nrc.data.remix import RemixData
    from nrc.io import load_manifest, resolve_data_root
    cfg = load_config(str(REPO / "configs" / "dl" / "gru_v8p2z12b.yaml"))
    t = cfg["train"]
    kw = dict(t["remix"], rms_norm_target=float(t["rms_norm_target"]), ext_mix=dict(t["ext_mix"], package=pkg))
    root = resolve_data_root(None)
    data = RemixData.from_manifest(root, load_manifest(root, "train"), REPO / "logs" / "noise_check.csv", **kw)
    rng = np.random.default_rng(int(t["seed"]))
    return [data.batch(rng, int(t["batch_size"])) for _ in range(n)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", default="data_ext/pkg/nrc_ext_z12")
    ap.add_argument("--ref", default="data_ext/pkg/nrc_ext_z10")
    ap.add_argument("--batches", type=int, default=3)
    args = ap.parse_args(argv)
    fails = 0
    pool = ExtPool(REPO_ROOT / args.pkg, corpora=CORPORA)
    print(f"[1] real package OK ({len(CORPORA)} corpora): {pool.summary()}")
    cases = []
    for c in CORPORA:
        for s in ("train_pool", "gen_dev", "gen_test"):
            rel = first(SPLITS_DIR / f"{c}_{s}.txt")
            assert rel is not None, (c, s)
            cases.append((c, s, rel))
    cases += [(e.split("/")[0], "excluded", e) for e in (first(SPLITS_DIR / n) for n in EXCLUDED_LISTS) if e]
    for c, s, rel in cases:
        with tempfile.TemporaryDirectory() as td:
            pkg = tiny_package(Path(td), rel, c)
            try:
                ExtPool(pkg)
                raised = False
            except AssertionError:
                raised = True
            ok = raised != (s == "train_pool")
            fails += not ok
            print(f"[2] {c:7s} {s:10s} {rel}: {'refused' if raised else 'loaded'} -> {'OK' if ok else 'FAIL'}")
    a, b = stream(args.pkg, args.batches), stream(args.ref, args.batches)
    same = all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    fails += not same
    print(f"[3] gru_v8p2z12b batch stream, {args.batches} batches: {args.pkg} vs {args.ref} "
          f"{'bit-identical -> OK' if same else 'DIFFER -> FAIL'}")
    print(f"z12 leak test: {len(cases) + 1} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
