"""exp/r2-ext: diagnose the steady ~0.6 kHz line in enhanced outputs (non-speech frames).
Same input path as inference (nrc.methods.gru_mask.enhance): rms_norm models run on x * target_rms / rms(x); gru_v5b
(configs/dl/gru_v5b_off.yaml) runs on x unscaled. The clean reference gets the same gain.
Non-speech frames (energy VAD on the clean reference, STFT frames 512 / 128): frame power < L_speech - VAD_DB, with
L_speech = mean power of the loudest 50 % of frames.
Per bin over non-speech frames (pooled over all files of the split):
  m, g, m*g (mean over TF bins), P_in = mean |X|^2, P_out = mean |STFT(istft(Y))|^2 (re-analysed output, so energy that
  overlap-add moves between bins counts), P_clean, ratio = P_out / P_in.
Per file: output pause spectrum prominence (bin power over the median of bins +-3 excluding itself), peak bin in 10-30,
  the noisy and clean prominence at that bin, and peak-bin pause power relative to the output speech level.
Run from the repo root (one process, CPU):
  python scripts/gen/r2_line_diag.py > logs/r2_line_diag.txt   (arrays -> logs/r2_line_diag.npz)
"""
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
VAD_DB = 15.0
MODELS = (("gru_v5b", False), ("gru_v8p2z3e", True), ("gru_v8p2zw80", True), ("gru_v8p2z9b", True),
          ("gru_v8p2z10a", True))
SPLITS = ("validation", "gen_unseen2_dev")
LO, HI = 10, 31  # bins 10..30
EPS = 1e-20


def prominence_db(p):
    """p (F,) power -> 10 log10(p[k] / median(p[k-3..k+3] without k)), nan at the edges."""
    out = np.full(p.shape, np.nan)
    for k in range(3, p.size - 3):
        nb = np.concatenate([p[k - 3:k], p[k + 1:k + 4]])
        out[k] = 10 * np.log10((p[k] + EPS) / (np.median(nb) + EPS))
    return out


def run(model, rmsn, root, split):
    man, sroot = load_manifest(root, split), split_root(root, split)
    F = model.n_bins
    acc = {k: np.zeros(F) for k in ("m", "g", "a", "pin", "pout", "pcl")}
    n_tf = 0
    files = []
    with torch.inference_mode():
        for _, row in man.iterrows():
            x = np.asarray(read_row(sroot, row, "noisy"), dtype=np.float64)
            s = np.asarray(read_row(sroot, row, "clean"), dtype=np.float64)
            gain = TARGET_RMS / max(float(np.sqrt(np.mean(x ** 2))), RMS_EPS) if rmsn else 1.0
            w = torch.from_numpy((x * gain).astype(np.float32))[None]
            X = model.stft(w)
            if model.mask_type == "polar":
                m, g, _ = model.polar_masks(X.abs())
                g = torch.ones_like(m) if g is None else g
            else:
                m, g = model.mask(X.abs()), None
                g = torch.ones_like(m)
            y = model.istft(model.apply_mask(X), length=w.shape[-1])
            Y = model.stft(y)
            S = model.stft(torch.from_numpy((s * gain).astype(np.float32))[None])
            ps = (S.abs() ** 2)[0].numpy().astype(np.float64)      # (F, T)
            fe = ps.sum(0)
            fe_db = 10 * np.log10(fe + EPS)
            top = np.sort(fe)[::-1][: max(1, int(np.ceil(fe.size / 2)))]
            l_sp = 10 * np.log10(top.mean() + EPS)
            ns = fe_db < l_sp - VAD_DB
            py = (Y.abs() ** 2)[0].numpy().astype(np.float64)
            px = (X.abs() ** 2)[0].numpy().astype(np.float64)
            if ns.sum() < 3:
                continue
            mm, gg = m[0].numpy().astype(np.float64), g[0].numpy().astype(np.float64)
            acc["m"] += mm[:, ns].sum(1)
            acc["g"] += gg[:, ns].sum(1)
            acc["a"] += (mm * gg)[:, ns].sum(1)
            acc["pin"] += px[:, ns].sum(1)
            acc["pout"] += py[:, ns].sum(1)
            acc["pcl"] += ps[:, ns].sum(1)
            n_tf += int(ns.sum())
            pyn, pxn, psn = py[:, ns].mean(1), px[:, ns].mean(1), ps[:, ns].mean(1)
            pr_y, pr_x, pr_s = prominence_db(pyn), prominence_db(pxn), prominence_db(psn)
            k = LO + int(np.nanargmax(pr_y[LO:HI]))
            yfe = py.sum(0)
            ytop = np.sort(yfe)[::-1][: max(1, int(np.ceil(yfe.size / 2)))]
            rel = 10 * np.log10(pyn[k] + EPS) - 10 * np.log10(ytop.mean() + EPS)
            files.append((k, pr_y[k], pr_x[k], pr_s[k], rel, int(ns.sum()),
                          10 * np.log10(pyn[k] / (pxn[k] + EPS) + EPS)))
    for k in acc:
        acc[k] /= max(n_tf, 1)
    return acc, np.array(files), n_tf


def main():
    root = resolve_data_root(None)
    save = {}
    for name, rmsn in MODELS:
        model = load_weights(str(REPO_ROOT / "weights" / f"{name}.pt"), device="cpu")
        for split in SPLITS:
            acc, f, n_tf = run(model, rmsn, root, split)
            tag = f"{name}__{split}"
            for k, v in acc.items():
                save[f"{tag}__{k}"] = v
            save[f"{tag}__files"] = f
            ratio = 10 * np.log10(acc["pout"] / (acc["pin"] + EPS) + EPS)
            pr_out, pr_in, pr_cl = (prominence_db(acc[k]) for k in ("pout", "pin", "pcl"))
            kp = LO + int(np.nanargmax(pr_out[LO:HI]))
            wid = [k for k in range(LO, HI) if pr_out[k] > 3.0]
            bins, cnt = np.unique(f[:, 0].astype(int), return_counts=True)
            order = np.argsort(cnt)[::-1][:4]
            print(f"##### {name} {split}: files {len(f)}, non-speech TF frames {n_tf}")
            print(f"pooled peak bin {kp} ({kp * 31.25:.1f} Hz), prominence out {pr_out[kp]:.1f} dB / in {pr_in[kp]:.1f}"
                  f" / clean {pr_cl[kp]:.1f}; bins with out prominence > 3 dB: {wid}")
            print("per-file peak bin (count): " + ", ".join(f"{bins[i]}:{cnt[i]}" for i in order)
                  + f"; median prominence out {np.median(f[:, 1]):.1f} dB, in at that bin {np.nanmedian(f[:, 2]):.1f},"
                  f" clean {np.nanmedian(f[:, 3]):.1f}; share files prom > 6 dB {np.mean(f[:, 1] > 6):.2f};"
                  f" peak-bin pause power rel. output speech level median {np.median(f[:, 4]):.1f} dB;"
                  f" out/in at peak bin median {np.median(f[:, 6]):+.1f} dB")
            print(" bin    Hz      m      g    m*g  out/in dB  prom_out  prom_in  prom_cl")
            for k in range(LO, HI):
                print(f"{k:4d} {k * 31.25:6.1f} {acc['m'][k]:6.3f} {acc['g'][k]:6.3f} {acc['a'][k]:6.3f}"
                      f" {ratio[k]:+9.2f} {pr_out[k]:+8.1f} {pr_in[k]:+8.1f} {pr_cl[k]:+8.1f}", flush=True)
    np.savez(REPO_ROOT / "logs" / "r2_line_diag.npz", **save)


if __name__ == "__main__":
    main()
