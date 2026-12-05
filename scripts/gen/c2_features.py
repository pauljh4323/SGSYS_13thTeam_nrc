"""exp/r2-c2: non-intrusive selector features (no clean audio) from the noisy input x and the four 16-bit outputs.

Outputs are read from scripts/enhance.py's cache: outputs/<cfg>/<split>/<noisy_path>. Writes outputs/c2/feat_<split>.csv.
m in M = (z11a, z12a, z12b, z12b_swa); k in K = (z12a, z12b, z12b_swa). All outputs are first LS-gain matched to x
(a = <y, x> / <y, y>), since rms_norm changes the output level. STFT Hann 512 / hop 128; 8 bands (edges in BAND_HZ).
  lvl                 active level of x (dBFS, 20 ms frames above -40 dB re the loudest)
  snr_m               10 log10(|y'|^2 / |x - y'|^2)       estimated input SNR from the output / residual split
  res_m_b             10 log10(E_b(x - y') / E_b(x))     residual energy per band, relative to the input
  flat_x, flat_m      mean spectral flatness (geometric / arithmetic power mean per frame)
  mk_m_{mean,std,lo,hi}  implied mask |Y'| / |X| (clipped to [0, 2]) over bins within 60 dB of the loudest: mean, std,
                      fraction < 0.1, fraction > 0.9
  vad                 fraction of 20 ms frames of y'_z11a above -40 dB re its loudest
  db_k_b              10 log10(E_b(y'_k) / E_b(y'_z11a)) per band
  corr_k, lsd_k       waveform correlation and log-spectral distance (dB) between y'_k and y'_z11a
  d_snr_k, d_mk_k, d_res_k_b, d_flat_k   differences k - z11a of the matching features
Feature sets: "full" = all columns; "diff" (per k) = the k-vs-z11a columns + snr_z11a + lvl (FEATSETS below).
Run: python scripts/gen/c2_features.py --split c2_train [--split gen_unseen3_dev ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from nrc.io import load_manifest, resolve_data_root, split_root  # noqa: E402

CFG = {"z11a": "gru_v8p2z11a", "z12a": "gru_v8p2z12a", "z12b": "gru_v8p2z12b", "z12b_swa": "gru_v8p2z12b_swa"}
M = tuple(CFG)
K = M[1:]
SR, NFFT, HOP = 16000, 512, 128
BAND_HZ = (0, 250, 500, 1000, 1500, 2000, 3000, 4500, 8001)
EPS = 1e-12


def read(p: Path) -> np.ndarray:
    x, sr = sf.read(str(p), dtype="float64")
    assert sr == SR and x.ndim == 1, p
    return x


def spec_pow(x):
    return np.abs(stft(x, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)[2]) ** 2


_F = np.arange(NFFT // 2 + 1) * SR / NFFT
BANDS = [(_F >= lo) & (_F < hi) for lo, hi in zip(BAND_HZ[:-1], BAND_HZ[1:])]


def band_e(P):
    return np.array([P[b].sum() for b in BANDS]) + EPS


def flat(P):
    g = np.exp(np.mean(np.log(P + EPS), axis=0)); a = np.mean(P, axis=0) + EPS
    return float(np.mean(g / a))


def active_ratio(x):
    n = x.size // 320
    e = np.mean(x[:n * 320].reshape(n, 320) ** 2, axis=1) + EPS
    return float(np.mean(10 * np.log10(e / e.max()) > -40))


def active_level(x):
    n = x.size // 320
    e = np.mean(x[:n * 320].reshape(n, 320) ** 2, axis=1) + EPS
    act = 10 * np.log10(e / e.max()) > -40
    return float(10 * np.log10(np.mean(e[act])))


def ls(y, ref):
    d = float(np.dot(y, y))
    return y * (float(np.dot(y, ref)) / d) if d > 0 else y


def feats(x, ys: dict) -> dict:
    f = {"lvl": active_level(x)}
    X = spec_pow(x); EX = band_e(X)
    f["flat_x"] = flat(X)
    keep = X > X.max() * 1e-6
    yl, P, EB = {}, {}, {}
    for m in M:
        y = ls(ys[m], x); yl[m] = y
        r = x - y
        f[f"snr_{m}"] = 10 * np.log10((np.dot(y, y) + EPS) / (np.dot(r, r) + EPS))
        res = 10 * np.log10(band_e(spec_pow(r)) / EX)
        for i, v in enumerate(res):
            f[f"res_{m}_{i}"] = v
        P[m] = spec_pow(y); EB[m] = band_e(P[m])
        f[f"flat_{m}"] = flat(P[m])
        mk = np.clip(np.sqrt(P[m] / (X + EPS)), 0, 2)[keep]
        f[f"mk_{m}_mean"], f[f"mk_{m}_std"] = float(mk.mean()), float(mk.std())
        f[f"mk_{m}_lo"], f[f"mk_{m}_hi"] = float(np.mean(mk < 0.1)), float(np.mean(mk > 0.9))
    f["vad"] = active_ratio(yl["z11a"])
    y0, P0 = yl["z11a"], P["z11a"]
    for k in K:
        yk = ls(yl[k], y0); Pk = spec_pow(yk)
        db = 10 * np.log10(band_e(Pk) / band_e(P0))
        for i, v in enumerate(db):
            f[f"db_{k}_{i}"] = v
        f[f"corr_{k}"] = float(np.corrcoef(yk, y0)[0, 1]) if np.std(yk) > 0 and np.std(y0) > 0 else 0.0
        act = P0.sum(axis=0) > P0.sum(axis=0).max() * 1e-4
        f[f"lsd_{k}"] = float(np.mean(np.sqrt(np.mean((10 * np.log10(Pk[:, act] + EPS) - 10 * np.log10(P0[:, act] + EPS)) ** 2,
                                                       axis=0))))
        f[f"d_snr_{k}"] = f[f"snr_{k}"] - f["snr_z11a"]
        f[f"d_flat_{k}"] = f[f"flat_{k}"] - f["flat_z11a"]
        for s in ("mean", "std", "lo", "hi"):
            f[f"d_mk_{k}_{s}"] = f[f"mk_{k}_{s}"] - f[f"mk_z11a_{s}"]
        for i in range(len(BANDS)):
            f[f"d_res_{k}_{i}"] = f[f"res_{k}_{i}"] - f[f"res_z11a_{i}"]
    return f


def featset(cols, name: str, k: str) -> list[str]:
    if name == "full":
        return [c for c in cols if c not in ("segment_id",)]
    own = [c for c in cols if c.startswith((f"db_{k}_", f"corr_{k}", f"lsd_{k}", f"d_snr_{k}", f"d_flat_{k}",
                                            f"d_mk_{k}_", f"d_res_{k}_"))]
    return own + ["snr_z11a", "lvl"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", action="append", required=True)
    a = ap.parse_args(argv)
    root = resolve_data_root(None)
    for s in a.split:
        man = load_manifest(root, s); sroot = split_root(root, s)
        rows = []
        for _, r in man.iterrows():
            x = read(sroot / r.noisy_path)
            ys = {m: read(REPO / "outputs" / c / s / r.noisy_path) for m, c in CFG.items()}
            assert all(y.size == x.size for y in ys.values()), r.segment_id
            rows.append({"segment_id": r.segment_id, **feats(x, ys)})
        out = REPO / "outputs" / "c2" / f"feat_{s}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        t = pd.DataFrame(rows)
        assert np.isfinite(t.drop(columns="segment_id").values).all(), s
        t.to_csv(out, index=False)
        print(f"{s}: {len(t)} files, {t.shape[1] - 1} features -> {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
