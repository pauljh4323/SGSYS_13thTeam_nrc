"""Check the vendored MP-SENet / ZipEnhancer and the P2 method (nrc.methods.p2_fusion) against the exp/r2-post results.

Per file of --split (manifest order, first --n files): the vendored model outputs (16-bit quantised as in ext_infer.py)
vs the cached outputs/ext_mpsenet_dns/<split>, outputs/ext_zipenhancer/<split> (torch 2.5.1 / modelscope envs):
waveform correlation, max |diff| in 16-bit LSB, bit-identical flag; the P2 output (written as main.py writes it,
nrc.io.to_pcm16) vs the cached outputs/r2post_p2/<split> (correlation, max LSB diff), and its PESQ-WB (nrc.metrics.pesq_wb,
pesq 0.0.4, on the 16-bit output) vs the per-file PESQ of outputs/r2post_p2/eval_<split>_pred.csv (eval.py --pred-dir).
Consistency check only: rows go to logs/r2_promote/verify_<split>.csv (resumable; --max-files per call), never to
results/experiments.csv. Splits: validation (data root) or gen/<name> (data/gen/<name>).
Run: conda run -n nrc python scripts/verify_vendored.py --split validation [--n 164] [--max-files 60]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from _common import REPO_ROOT

from nrc.io import resolve_data_root, to_pcm16
from nrc.methods import gru_mask, p2_fusion
from nrc.models import postfilt
from nrc.metrics import pesq_wb

OUT = REPO_ROOT / "logs" / "r2_promote"


def split_dir(split: str) -> Path:
    if split in ("validation", "train"):
        return resolve_data_root(None) / split
    return REPO_ROOT / "data" / "gen" / split


def corr(a, b) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    from nrc.ext import mpsenet, zipenhancer
    d = split_dir(a.split)
    root = d.parent if a.split in ("validation", "train") else d
    man = pd.read_csv(d / "samples.csv", encoding="utf-8-sig")
    man = man.iloc[: a.n] if a.n else man
    ref = pd.read_csv(REPO_ROOT / "outputs" / "r2post_p2" / f"eval_{a.split}_pred.csv").set_index("segment_id")
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / f"verify_{a.split}.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.is_file() else []
    done = {r["segment_id"] for r in rows}
    p = dict(weights="weights/gru_v8p2z11a.pt", level_mode="rms_norm", target_rms=0.079130)
    p2_fusion.load_all(p["weights"], "weights/post_p2.pt", "weights/mpsenet_dns.pt", "weights/zipenhancer.pt")
    new = 0
    for r in man.itertuples():
        if r.segment_id in done:
            continue
        if a.max_files and new >= a.max_files:
            break
        new += 1
        name = Path(r.noisy_path).name
        x, _ = sf.read(str(root / r.noisy_path), dtype="float64")
        c, _ = sf.read(str(root / r.clean_path), dtype="float64")
        t0 = time.perf_counter()
        m = mpsenet.enhance(x, REPO_ROOT / "weights/mpsenet_dns.pt")
        t1 = time.perf_counter()
        q = zipenhancer.enhance(x, REPO_ROOT / "weights/zipenhancer.pt")
        t2 = time.perf_counter()
        t2b = time.perf_counter()
        z = gru_mask.enhance(x, 16000, device="cpu", level_norm=True, **p)
        y = postfilt.enhance(p2_fusion._post("weights/post_p2.pt"), x, [z, m, q])  # = p2_fusion.enhance, models run once
        t3 = time.perf_counter() - (t2b - t2)
        y16 = to_pcm16(y)[0].astype(np.float64) / 32768.0
        row = {"segment_id": r.segment_id}
        for k, v, sub in (("mp", m, "ext_mpsenet_dns"), ("zip", q, "ext_zipenhancer"), ("p2", y16, "r2post_p2")):
            cached, _ = sf.read(str(REPO_ROOT / "outputs" / sub / a.split / name), dtype="float64")
            row[f"{k}_corr"] = corr(v, cached)
            row[f"{k}_maxlsb"] = float(np.max(np.abs(v - cached)) * 32768)
            row[f"{k}_ident"] = bool(np.array_equal(v, cached))
        row["p2_pesq"] = pesq_wb(c, y16)[0]
        row["p2_pesq_eval"] = float(ref.loc[r.segment_id, "pesq"])
        row["p2_pesq_diff"] = row["p2_pesq"] - row["p2_pesq_eval"]
        row.update(mp_s=t1 - t0, zip_s=t2 - t1, p2_s=t3 - t0)
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv, index=False)
    df = pd.DataFrame(rows)
    left = len(man) - len(df)
    print(f"{a.split}: {len(df)} / {len(man)} files ({new} this call, {left} left) -> {csv.relative_to(REPO_ROOT).as_posix()}")
    if len(df):
        for k in ("mp", "zip", "p2"):
            print(f"  {k}: corr min {df[f'{k}_corr'].min():.6f} median {df[f'{k}_corr'].median():.6f}, max LSB diff "
                  f"{df[f'{k}_maxlsb'].max():.0f}, bit-identical {int(df[f'{k}_ident'].sum())}/{len(df)}")
        print(f"  P2 PESQ mean {df.p2_pesq.mean():.4f} vs eval {df.p2_pesq_eval.mean():.4f} (diff {df.p2_pesq_diff.mean():+.4f}, "
              f"max |file diff| {df.p2_pesq_diff.abs().max():.4f}); wall s/file mp {df.mp_s.mean():.2f} zip "
              f"{df.zip_s.mean():.2f} p2 total {df.p2_s.mean():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
