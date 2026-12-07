"""exp/r2-ext eighth batch: how much the polar heads are used (gru_v8p2z9a / gru_v8p2z9b), per input SNR.
Same input path as inference (nrc.methods.gru_mask.enhance, level_mode rms_norm): x * target_rms / rms(x) -> STFT ->
polar_masks. Statistics over all STFT bins of all files in a split (each file 48000 samples -> 257 x 376 bins):
  mean |phi| (degrees), share of bins with |phi| > 10 degrees, the same share among speech-dominated bins (m > 0.5),
  and with polar_gain: share of bins with total magnitude m * g > 1 and the mean of m * g over those bins.
Run from the repo root:
  python scripts/gen/r2_z9_mask_stats.py gru_v8p2z9a gru_v8p2z9b > logs/r2_z9_mask_stats.txt
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from nrc.io import load_manifest, read_row, resolve_data_root, split_root  # noqa: E402
from nrc.methods.gru_mask import RMS_EPS  # noqa: E402
from nrc.models.gru_mask import load_weights  # noqa: E402

TARGET_RMS = 0.079130
SPLITS = ("validation", "gen_low")
TH = math.radians(10.0)


def stats(model, root, split):
    man, root = load_manifest(root, split), split_root(root, split)  # gen_* / val_remix live under their own root
    acc = {}
    with torch.no_grad():
        for _, row in man.iterrows():
            x = np.asarray(read_row(root, row, "noisy"), dtype=np.float64)
            gain = TARGET_RMS / max(float(np.sqrt(np.mean(x ** 2))), RMS_EPS)
            w = torch.from_numpy((x * gain).astype(np.float32))[None]
            m, g, phi = model.polar_masks(model.stft(w).abs())
            a = m if g is None else m * g
            ap, sp = phi.abs(), m > 0.5
            k = row["target_snr_db"]
            s = acc.setdefault(k, np.zeros(7))
            s += [ap.numel(), float(ap.sum()), float((ap > TH).sum()), float(sp.sum()), float((sp & (ap > TH)).sum()),
                  float((a > 1).sum()), float(a[a > 1].sum())]
    return acc


def line(label, s, gain):
    out = (f"{label:>8s}  n_bins {int(s[0]):>10d}  mean|phi| {math.degrees(s[1] / s[0]):6.2f} deg  "
           f"|phi|>10deg {100 * s[2] / s[0]:6.2f} %  (m>0.5 bins: {100 * s[4] / max(s[3], 1):6.2f} %)")
    if gain:
        out += f"  m*g>1 {100 * s[5] / s[0]:6.2f} %  mean m*g there {s[6] / max(s[5], 1):.4f}"
    return out


def main(models):
    root = resolve_data_root(None)
    for name in models:
        model = load_weights(str(REPO_ROOT / "weights" / f"{name}.pt"), device="cpu")
        gain = bool(model.polar_gain)
        for split in SPLITS:
            acc = stats(model, root, split)
            print(f"##### {name} {split}")
            for k in sorted(acc):
                print(line(f"{k:g} dB", acc[k], gain))
            print(line("all", sum(acc.values()), gain), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
