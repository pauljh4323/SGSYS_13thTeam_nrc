"""exp/r2-ext 0.66 kHz line: per-bin figure from logs/r2_line_diag.npz (scripts/gen/r2_line_diag.py).
Non-speech frames of gen_unseen2_dev: (top) mean total mask m * g, (bottom) output / input power ratio, bins 10-30.
  python scripts/gen/r2_line_figure.py  -> docs/figures/r2_line_bins.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MODELS = [("gru_v5b", "v5b", "#257de0", "o"), ("gru_v8p2z3e", "z3e", "#f47230", "s"),
          ("gru_v8p2zw80", "zw80", "#00b894", "^"), ("gru_v8p2z9b", "z9b", "#f2a600", "D"),
          ("gru_v8p2z10a", "z10a", "#ee7fac", "v")]
SPLIT = "gen_unseen2_dev"
K = np.arange(10, 31)

d = np.load(REPO / "logs" / "r2_line_diag.npz")
fig, ax = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
for name, lab, col, mk in MODELS:
    a = d[f"{name}__{SPLIT}__a"][K]
    r = 10 * np.log10(d[f"{name}__{SPLIT}__pout"][K] / d[f"{name}__{SPLIT}__pin"][K])
    hz = K * 31.25
    ax[0].plot(hz, a, color=col, lw=2, marker=mk, ms=5, label=lab)
    ax[1].plot(hz, r, color=col, lw=2, marker=mk, ms=5, label=lab)
for x in ax:
    x.axvspan(20.5 * 31.25, 22.5 * 31.25, color="#999999", alpha=0.18, lw=0)
    x.grid(True, color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        x.spines[s].set_visible(False)
ax[0].set_ylabel("mean total mask m·g")
ax[1].set_ylabel("output / input power (dB)")
ax[1].set_xlabel("frequency (Hz); shaded = bins 21–22 (656–688 Hz)")
ax[0].set_title("Non-speech frames, gen_unseen2_dev (328 files): fixed-bin mask leak at ~0.66 kHz", fontsize=10, loc="left")
ax[0].legend(ncol=5, fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
out = REPO / "docs" / "figures" / "r2_line_bins.png"
fig.savefig(out, dpi=150)
print(out)
