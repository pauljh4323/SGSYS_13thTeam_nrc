"""exp/r2-shape D2: does any stage of P2 zero the end of the file (torch.istft without length=)?

For each model's outputs: mean |x| over the last 256 samples vs the previous 256 (ratio last/prev), and the number of
files whose last 128 / 256 samples are exactly zero. Clean and noisy inputs give the natural ratio.
  cached: 16-bit outputs already on disk (z11a, MP-SENet DNS, ZipEnhancer, P2) on validation + gen_unseen3_dev
  fresh:  the vendored main.py-path models run in float (quantize=False) on --fresh N validation files
Run from the repo root (env nrc): python scripts/gen/r2_shape_tail.py --fresh 4 > logs/r2_shape/tail.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

SETS = {"validation": ROOT / "data/noise_reduction_challenge", "gen_unseen3_dev": ROOT / "data/gen/gen_unseen3_dev"}
SOURCES = {"z11a": "outputs/gru_v8p2z11a/{s}/noisy", "mpsenet_dns": "outputs/ext_mpsenet_dns/{s}",
           "zipenhancer": "outputs/ext_zipenhancer/{s}", "p2": "outputs/r2post_p2/{s}"}


def tail_stats(x: np.ndarray) -> tuple[float, float, bool, bool]:
    last, prev = np.mean(np.abs(x[-256:])), np.mean(np.abs(x[-512:-256]))
    return last, prev, not np.any(x[-128:]), not np.any(x[-256:])


def summarize(name, rows):
    a = np.array([r[:2] for r in rows])
    ratio = a[:, 0] / np.maximum(a[:, 1], 1e-12)
    z128 = sum(r[2] for r in rows)
    z256 = sum(r[3] for r in rows)
    print(f"  {name:<12} n={len(rows):>3}  mean|x| last256 {a[:, 0].mean():.5f}  prev256 {a[:, 1].mean():.5f}  "
          f"ratio of means {a[:, 0].mean() / a[:, 1].mean():.3f}  median ratio {np.median(ratio):.3f}  "
          f"min ratio {ratio.min():.3f}  last128 all-zero {z128}  last256 all-zero {z256}")


def manifest(s):
    root = SETS[s]  # manifest paths are relative to this folder (validation: the data root)
    return root, pd.read_csv((root / "validation" if s == "validation" else root) / "samples.csv",
                             encoding="utf-8-sig")


def cached():
    for s in SETS:
        root, m = manifest(s)
        print(f"\n[cached 16-bit outputs] {s} (n={len(m)})")
        for kind in ("clean", "noisy"):
            summarize(kind, [tail_stats(sf.read(root / p)[0]) for p in m[f"{kind}_path"]])
        for src, pat in SOURCES.items():
            d = ROOT / pat.format(s=s)
            rows = [tail_stats(sf.read(d / Path(p).name)[0]) for p in m.noisy_path]
            summarize(src, rows)


def fresh(n):
    from nrc.ext import mpsenet, zipenhancer
    from nrc.methods import gru_mask, p2_fusion
    root, m = manifest("validation")
    m = m.iloc[:n]
    print(f"\n[fresh float outputs, vendored main.py-path models, quantize=False] validation first {n} files")
    out = {k: [] for k in ("z11a", "mpsenet_dns", "zipenhancer", "p2_float")}
    for p in m.noisy_path:
        x = sf.read(root / p)[0]
        out["z11a"].append(tail_stats(gru_mask.enhance(x, 16000, weights="weights/gru_v8p2z11a.pt", device="cpu",
                                                       level_norm=True, level_mode="rms_norm", target_rms=0.079130)))
        out["mpsenet_dns"].append(tail_stats(mpsenet.enhance(x, ROOT / "weights/mpsenet_dns.pt", quantize=False)))
        out["zipenhancer"].append(tail_stats(zipenhancer.enhance(x, ROOT / "weights/zipenhancer.pt", quantize=False)))
        out["p2_float"].append(tail_stats(p2_fusion.enhance(x, 16000)))
    for k, rows in out.items():
        summarize(k, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fresh", type=int, default=0)
    a = ap.parse_args()
    print("D2 istft tail check: mean |x| of the last 256 samples vs the previous 256 (48000-sample files)")
    cached()
    if a.fresh:
        fresh(a.fresh)


if __name__ == "__main__":
    main()
