"""exp/r2-post: run a trained post-filter (P1 / P2) on an eval split -> outputs/<name>/<split>[_gain<g>dB]/ (16-bit).

z11a runs in-process (nrc.methods.gru_mask, weights/gru_v8p2z11a.pt, rms_norm; float output, as main.py would pass it
on). P2's MP-SENet DNS / ZipEnhancer outputs are the cached 16-bit outputs of scripts/gen/ext_infer.py
(outputs/ext_mpsenet_dns/<split>, outputs/ext_zipenhancer/<split>); both models normalise the input level, and the
post-filter LS-matches every candidate, so for the level probe (validation x 10^(g/20), float, no quantisation) the
cached 0 dB outputs are used unchanged. Timing: per-file wall time of z11a + post-filter is written to the log.
Run (env nrc): python scripts/gen/r2_post_infer.py --ckpt outputs/ckpt/post_p1/best.pt --name r2post_p1 --split S [--gain G]
Score: scripts/eval.py --config configs/post/<name>.yaml --split S --pred-dir outputs/<name>/<dir> [--input-gain-db G]
"""
from __future__ import annotations

import argparse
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

Z11A = dict(weights="weights/gru_v8p2z11a.pt", level_norm=True, level_mode="rms_norm", target_rms=0.079130)
EXT = {"mpdns": "ext_mpsenet_dns", "zip": "ext_zipenhancer"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, nargs="+",
                    help="one post-filter, or several = P2-ens (complex-STFT mean, postfilt.enhance_ens; exp/r2-p3)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="chunked run: skip files already written, do at most N")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    models = [postfilt.load(REPO / c) for c in a.ckpt]
    assert len({m.k for m in models}) == 1, "ensemble members differ in K"
    extra = ["mpdns", "zip"][: models[0].k - 1]
    root, df = split_files(a.split)
    sub = a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB"
    out = REPO / "outputs" / a.name / sub
    out.mkdir(parents=True, exist_ok=True)
    g = 1.0 if a.gain is None else 10 ** (a.gain / 20)
    tz, tp, done = [], [], 0
    tlog = out.parent / f"{sub}_timing.csv"
    for i, r in enumerate(df.itertuples()):
        name = Path(r.noisy_path).name
        if a.limit is not None and (out / name).is_file():
            continue
        if a.limit is not None and done >= a.limit:
            break
        done += 1
        x, sr = sf.read(str(root / r.noisy_path), dtype="float64")
        x = x * g
        t0 = time.perf_counter()
        z = gru_mask.enhance(x, sr, device="cpu", **Z11A)
        t1 = time.perf_counter()
        cands = [z]
        for k in extra:
            o, _ = sf.read(str(REPO / "outputs" / EXT[k] / a.split / name), dtype="float64")
            cands.append(np.pad(o, (0, max(0, len(x) - len(o))))[:len(x)])
        y = (postfilt.enhance(models[0], x, cands) if len(models) == 1
             else postfilt.enhance_ens(models, x, cands))
        tz.append(t1 - t0)
        tp.append(time.perf_counter() - t1)
        sf.write(str(out / name), y, 16000, subtype="PCM_16")
        with open(tlog, "a", encoding="utf-8") as f:
            f.write(f"{name},{tz[-1]:.4f},{tp[-1]:.4f}\n")
        if (i + 1) % 100 == 0:
            print(f"{sub}: {i + 1}/{len(df)}", flush=True)
    left = sum(not (out / Path(p).name).is_file() for p in df.noisy_path)
    print(f"{a.name} {sub}: {done} files this run, {left} left of {len(df)} -> {out.relative_to(REPO)}; wall s/file "
          f"z11a {np.mean(tz) if tz else 0:.3f}, post-filter {np.mean(tp) if tp else 0:.3f} ({a.threads} threads)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
