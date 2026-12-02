"""Report figures for the round-2 candidate: noisy / enhanced / clean spectrograms of 5 representative files
(exp/r2-ext, CJY review step 4). Run: python scripts/gen/r2_final_figures.py --config configs/dl/<cfg>.yaml

File choice (deterministic, fixed before looking at any figure): within each category, the file whose PESQ in
outputs/<config>/eval_<split>.csv (scripts/eval.py) is the median of the category (lower median, ties by segment_id):
  babble     gen_unseen2_test, WHAM! (restaurant / cafe babble), 0 dB
  broadband  validation, noise_category broadband_noise
  tonal      gen_unseen2_test, UrbanSound8K siren
  impulsive  gen_unseen_test, ESC-50 clock_tick / mouse_click / keyboard_typing / footsteps / clapping /
             glass_breaking / can_opening / fireworks
  low_snr    gen_low, -10 dB copy (_gl1)
The enhanced signal is produced like main.py (config method, 16-bit). Figures -> docs/figures/r2_final/<cat>.png
(< 300 KB each); the PESQ / SNR in the titles come from the eval CSVs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from plot_spectrograms import DB_RANGE, MAX_BYTES, spec_db  # noqa: E402

from _common import load_config  # noqa: E402
from nrc.io import load_manifest, read_row, resolve_data_root, split_root, to_pcm16  # noqa: E402
from nrc.methods import get_method  # noqa: E402

IMPULSIVE = {"clock_tick", "mouse_click", "keyboard_typing", "footsteps", "clapping", "glass_breaking", "can_opening",
             "fireworks"}
PICKS = {
    "babble": ("gen_unseen2_test", lambda m: (m.noise_collection == "wham") & (m.target_snr_db == 0)),
    "broadband": ("validation", lambda m: m.noise_category == "broadband_noise"),
    "tonal": ("gen_unseen2_test", lambda m: (m.noise_collection == "us8k") & (m.noise_category == "siren")),
    "impulsive": ("gen_unseen_test", lambda m: (m.noise_collection == "esc50") & m.noise_category.isin(IMPULSIVE)),
    "low_snr": ("gen_low", lambda m: m.segment_id.str.endswith("_gl1")),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    enhance = get_method(cfg["method"], **cfg["params"])
    data_root = resolve_data_root(None)
    out_dir = REPO / "docs" / "figures" / "r2_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cat, (split, sel) in PICKS.items():
        man = load_manifest(data_root, split)
        root = split_root(data_root, split)
        ev = pd.read_csv(REPO / "outputs" / cfg["name"] / f"eval_{split}.csv").set_index("segment_id")
        g = man[sel(man)].copy()
        g["pesq"] = ev.loc[g.segment_id, "pesq"].values
        g = g.sort_values(["pesq", "segment_id"]).reset_index(drop=True)
        row = g.iloc[(len(g) - 1) // 2]
        s = ev.loc[row.segment_id]
        sr = int(row.sample_rate_hz)
        clean, noisy = read_row(root, row, "clean"), read_row(root, row, "noisy")
        enhanced = to_pcm16(enhance(noisy, sr=sr))[0].astype(np.float64) / 32768.0
        specs = [spec_db(x / max(np.sqrt(np.mean(x ** 2)), 1e-9), sr) for x in (noisy, enhanced, clean)]
        vmax = max(float(d.max()) for _, _, d in specs)
        fig, axes = plt.subplots(3, 1, figsize=(7.0, 6.6), sharex=True, constrained_layout=True)
        for ax, (f, t, d), label in zip(axes, specs, ("noisy", f"enhanced ({cfg['name']})", "clean")):
            im = ax.pcolormesh(t, f, d, vmin=vmax - DB_RANGE, vmax=vmax, cmap="magma", shading="auto", rasterized=True)
            ax.set_ylabel("kHz")
            ax.set_title(label, fontsize=9, loc="left")
        axes[-1].set_xlabel("time (s)")
        fig.colorbar(im, ax=axes, label="dB (each panel RMS-normalised)", shrink=0.9)
        fig.suptitle(f"{cat}: {split} {row.segment_id} | {row.noise_collection}:{row.noise_category} | "
                     f"{row.target_snr_db:g} dB | PESQ {s.pesq - s.delta_pesq:.2f} -> {s.pesq:.2f} "
                     f"(median of {len(g)})", fontsize=8)
        out = out_dir / f"{cat}.png"
        fig.savefig(out, dpi=90)
        plt.close(fig)
        Image.open(out).convert("RGB").quantize(colors=256).save(out, optimize=True)
        assert out.stat().st_size < MAX_BYTES, out
        print(f"{cat}: {out.relative_to(REPO).as_posix()} {split} {row.segment_id} {row.noise_collection}:"
              f"{row.noise_category} {row.target_snr_db:g} dB PESQ {s.pesq - s.delta_pesq:.3f} -> {s.pesq:.3f} "
              f"SNR {s.snr_db:.2f} dB (n {len(g)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
