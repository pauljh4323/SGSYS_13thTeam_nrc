"""Leakage test for the z10 ext_mix pool (exp/r2-ext): the loader must refuse any gen_dev / gen_test / excluded noise.

1. The real package (default data_ext/pkg/nrc_ext_z10) loads through ExtPool with corpora = all six; every noise rel is
   in a train_pool list.
2. For every corpus, one gen_dev rel, one gen_test rel and (where present) one excluded rel are each put into a tiny
   temporary package (1 LibriSpeech row + 1 noise row, both synthetic int16); ExtPool must raise AssertionError for each.
   A control package with a train_pool rel must load.
Run: python -I scripts/gen/z10_leak_test.py [--pkg data_ext/pkg/nrc_ext_z10]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nrc.data.extpool import CORPORA as _ALL, REPO_ROOT, SPLITS_DIR, ExtPool, ShardWriter  # noqa: E402

CORPORA = _ALL[:6]  # the z10 corpora (exp/r2-final appended cochl / tau; scripts/gen/z12_leak_test.py covers all 8)


def first(path: Path) -> str | None:
    if not path.is_file():
        return None
    return next((ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()), None)


def tiny_package(d: Path, rel: str, corpus: str) -> Path:
    rng = np.random.default_rng(0)
    w = ShardWriter(d / "librispeech", ["speaker", "chapter", "utt", "rms"])
    w.add((rng.standard_normal(48000) * 3000).astype(np.int16), speaker="1", chapter="1", utt="1", rms=0.09)
    w.close()
    w = ShardWriter(d / "noise_pool", ["corpus", "rel", "status", "orig_len"])
    w.add((rng.standard_normal(16000) * 3000).astype(np.int16), corpus=corpus, rel=rel, status="kept", orig_len=16000)
    w.close()
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", default="data_ext/pkg/nrc_ext_z10")
    args = ap.parse_args(argv)
    fails = 0
    pool = ExtPool(REPO_ROOT / args.pkg, corpora=CORPORA)
    print(f"[1] real package OK: {pool.summary()}")
    excluded = [first(SPLITS_DIR / n) for n in ("excluded.txt", "excluded_new.txt")]
    cases = []
    for c in CORPORA:
        for s in ("train_pool", "gen_dev", "gen_test"):
            rel = first(SPLITS_DIR / f"{c}_{s}.txt")
            assert rel is not None, (c, s)
            cases.append((c, s, rel))
    cases += [(e.split("/")[0], "excluded", e) for e in excluded if e]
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
    print(f"leak test: {len(cases)} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
