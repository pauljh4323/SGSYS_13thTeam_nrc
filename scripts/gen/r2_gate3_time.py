"""exp/r2-gate3 task 4: post-filter stage CPU time per file, P2 vs P2-ens / P3a / P3b, interleaved on the same 20
validation files (first 20 manifest rows; z11a in-process, cached MP-SENet / ZipEnhancer outputs; 4 threads, 3 passes).
The front end (z11a + MP-SENet DNS + ZipEnhancer) is identical for all four, so its cost is measured once with main.py.
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "gen"))
from ext_infer import split_files  # noqa: E402
from nrc.methods import gru_mask  # noqa: E402
from nrc.models import postfilt  # noqa: E402
from r2_gate3_infer import CANDS, CK  # noqa: E402
from r2_post_infer import EXT, Z11A  # noqa: E402

torch.set_num_threads(4)
nets = {c: [postfilt.load(REPO / CK.format(d)) for d in CANDS[c]] for c in ("p2", "p2ens", "p3a", "p3b")}
root, df = split_files("validation")
data = []
for r in df.head(20).itertuples():
    name = Path(r.noisy_path).name
    x, sr = sf.read(str(root / r.noisy_path), dtype="float64")
    c = [gru_mask.enhance(x, sr, device="cpu", **Z11A)]
    for k in ("mpdns", "zip"):
        o, _ = sf.read(str(REPO / "outputs" / EXT[k] / "validation" / name), dtype="float64")
        c.append(o[:len(x)])
    data.append((x, c))
t = {k: [] for k in nets}
for _ in range(3):
    for x, c in data:
        for k, ms in nets.items():
            t0 = time.perf_counter()
            postfilt.enhance(ms[0], x, c) if len(ms) == 1 else postfilt.enhance_ens(ms, x, c)
            t[k].append(time.perf_counter() - t0)
for k, v in t.items():
    print(f"{k:6s} post-filter {np.mean(v):.3f} s/file (median {np.median(v):.3f}), extra vs P2 "
          f"{np.mean(v) - np.mean(t['p2']):+.3f} s/file, x483 {483 * (np.mean(v) - np.mean(t['p2'])) / 60:+.1f} min")
