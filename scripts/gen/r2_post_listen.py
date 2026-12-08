"""exp/r2-post: spectrograms + objective artifact proxies for 5 G_unseen3_test files (clean / noisy / z11a / P1 / P2).

Files (deterministic): first segment_id (sorted) for cochl -5 dB, tau 0 dB, cochl 5 dB, tau 10 dB, plus the file with the
lowest P2 - z11a PESQ delta. Proxies per output (level-matched to clean by magnitude LS, STFT 512/128):
  resid_db  = residual energy in speech-absent frames (clean frame energy < max - 40 dB) relative to clean speech energy
  flux      = mean |frame-to-frame log-magnitude change| in those frames (isolated tonal bursts = musical noise -> high)
  lsd       = log-spectral distance (dB) to clean in speech-active frames (speech distortion)
Figures -> docs/figures/r2_post_<segment_id>.png; wavs -> outputs/listen/r2_post/. No PESQ is computed here.
Run (env nrc): python scripts/gen/r2_post_listen.py > logs/r2_post/listen.txt
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import stft  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
S = "gen_unseen3_test"
D = REPO / "data" / "gen" / S
OUT = {"z11a": REPO / "outputs" / "gru_v8p2z11a" / S / "noisy", "P1": REPO / "outputs" / "r2post_p1" / S,
       "P2": REPO / "outputs" / "r2post_p2" / S}


def mag(x):
    return np.abs(stft(x, 16000, nperseg=512, noverlap=384)[2])


def proxies(c, y):
    C, Y = mag(c), mag(y)
    Y = Y * (C * Y).sum() / max((Y * Y).sum(), 1e-12)
    e = 10 * np.log10((C ** 2).sum(0) + 1e-12)
    sil, act = e < e.max() - 40, e >= e.max() - 40
    lY = 20 * np.log10(Y + 1e-6)
    r = {"resid_db": 10 * np.log10((Y[:, sil] ** 2).sum() / (C[:, act] ** 2).sum() + 1e-12) if sil.any() else np.nan,
         "flux": np.abs(np.diff(lY[:, sil], axis=1)).mean() if sil.sum() > 1 else np.nan,
         "lsd": np.sqrt(((20 * np.log10(C[:, act] + 1e-6) - lY[:, act]) ** 2).mean(0)).mean()}
    return r


def main() -> int:
    m = pd.read_csv(D / "samples.csv").sort_values("segment_id")
    p = {k: pd.read_csv(REPO / "outputs" / v / f).set_index("segment_id").pesq for k, v, f in
         [("z11a", "gru_v8p2z11a", f"eval_{S}.csv"), ("P1", "r2post_p1", f"eval_{S}_pred.csv"),
          ("P2", "r2post_p2", f"eval_{S}_pred.csv")]}
    ids = [m[(m.noise_collection == c) & (m.target_snr_db == t)].segment_id.iloc[0]
           for c, t in [("cochl", -5), ("tau", 0), ("cochl", 5), ("tau", 10)]]
    ids.append((p["P2"] - p["z11a"].loc[p["P2"].index]).idxmin())
    lis = REPO / "outputs" / "listen" / "r2_post"
    lis.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid in ids:
        r = m.set_index("segment_id").loc[sid]
        name = Path(r.noisy_path).name
        c, _ = sf.read(str(D / r.clean_path))
        sig = {"clean": c, "noisy": sf.read(str(D / r.noisy_path))[0]}
        sig.update({k: sf.read(str(v / name))[0] for k, v in OUT.items()})
        fig, ax = plt.subplots(1, 5, figsize=(16, 3), sharey=True)
        for a, (k, x) in zip(ax, sig.items()):
            f, t, z = stft(x, 16000, nperseg=512, noverlap=384)
            a.pcolormesh(t, f / 1000, 20 * np.log10(np.abs(z) + 1e-10), shading="auto", cmap="magma",
                         vmin=20 * np.log10(np.abs(z).max() + 1e-10) - 80)
            ttl = k if k not in p else f"{k} PESQ {p[k][sid]:.2f}"
            a.set_title(ttl, fontsize=9)
            a.set_xlabel("s")
        ax[0].set_ylabel("kHz")
        fig.suptitle(f"{sid} ({r.noise_collection}/{r.noise_category}, {r.target_snr_db:g} dB)", fontsize=10)
        fig.tight_layout()
        fig.savefig(REPO / "docs" / "figures" / f"r2_post_{sid}.png", dpi=70)
        plt.close(fig)
        for k, x in sig.items():
            if k != "clean":
                sf.write(str(lis / f"{sid}_{k}.wav"), x, 16000, subtype="PCM_16")
        shutil.copy(D / r.clean_path, lis / f"{sid}_clean.wav")
        for k in OUT:
            rows.append(dict(segment_id=sid, corpus=r.noise_collection, cat=r.noise_category, snr=r.target_snr_db,
                             model=k, pesq=p[k][sid], **proxies(c, sig[k])))
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(d.round(3).to_string(index=False))
    print("\nmean over the 5 files:\n" + d.groupby("model")[["pesq", "resid_db", "flux", "lsd"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
