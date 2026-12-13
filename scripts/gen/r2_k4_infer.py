"""exp/r2-k4loco: K4-ch96 / K4-ch64 (+ report-only control P2-ens + peak 0.9) outputs on one eval split.

Same calls as main.py with configs/post/k4_ch{96,64}.yaml (p2_fusion: z11a in-process float, 16-bit MP-SENet DNS /
ZipEnhancer outputs, TF-Locoformer DNS float, postfilt.enhance, output scaled to peak 0.9, 16-bit write), shared across
candidates (16-bit write = main.py's to_pcm16): z11a and TF-Locoformer run once per file; MP-SENet / ZipEnhancer come from the cached 0 dB outputs
(outputs/ext_*/<split>, as in exp/r2-gate3, also for the level probe: both normalise the input RMS internally).
TF-Locoformer has no input normalisation, so it runs on the actually gained input; its output is cached as float32 .npy
(computed in float32, so the cache is exact) under outputs/ext_tfloco/<split>[_gain<g>dB]/.
Outputs: outputs/r2k4_<cand>/<split>[_gain<g>dB]/ ; timing outputs/r2k4_<cand>/<sub>_timing.csv (z11a s, tfloco s, post s).
Resumable: a file is skipped when every candidate's output exists. --limit N = chunked run.
Run (env nrc): python scripts/gen/r2_k4_infer.py --split S [--gain G] [--limit 20] [--cands ch96 ch64 p2ens_pk]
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
from nrc.ext import tflocoformer  # noqa: E402
from nrc.io import to_pcm16  # noqa: E402
from nrc.methods import gru_mask  # noqa: E402
from nrc.models import postfilt  # noqa: E402
from r2_post_infer import EXT, Z11A  # noqa: E402

OUT_PEAK = 0.9
TF = REPO / "weights" / "tfloco_dns.pt"
CANDS = {"ch96": ["weights/post_k4_ch96.pt"], "ch64": ["weights/post_k4_ch64.pt"],
         "p2ens_pk": ["weights/post_p2.pt"] + [f"weights/post_p2_s{s}.pt" for s in (1, 3, 4, 5)]}  # control, report only


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--cands", nargs="+", default=["ch96", "ch64"], choices=list(CANDS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    nets = {c: [postfilt.load(REPO / p) for p in CANDS[c]] for c in a.cands}
    root, df = split_files(a.split)
    sub = a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB"
    outs = {c: REPO / "outputs" / f"r2k4_{c}" / sub for c in a.cands}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    tfc = REPO / "outputs" / "ext_tfloco" / sub
    tfc.mkdir(parents=True, exist_ok=True)
    g = 1.0 if a.gain is None else 10 ** (a.gain / 20)
    done, tz, ttf = 0, [], []
    tp = {c: [] for c in a.cands}
    for r in df.itertuples():
        name = Path(r.noisy_path).name
        if all((outs[c] / name).is_file() for c in a.cands):
            continue
        if a.limit is not None and done >= a.limit:
            break
        done += 1
        x, sr = sf.read(str(root / r.noisy_path), dtype="float64")
        x = x * g
        t0 = time.perf_counter()
        z = gru_mask.enhance(x, sr, device="cpu", **Z11A)
        tz.append(time.perf_counter() - t0)
        cands = [z]
        for k in ("mpdns", "zip"):
            o, _ = sf.read(str(REPO / "outputs" / EXT[k] / a.split / name), dtype="float64")
            cands.append(np.pad(o, (0, max(0, len(x) - len(o))))[:len(x)])
        tf_path = tfc / (name + ".npy")
        tf_s = 0.0
        if any(ms[0].k == 4 for ms in nets.values()):
            if tf_path.is_file():
                tf = np.load(tf_path).astype(np.float64)
            else:
                t1 = time.perf_counter()
                tf = tflocoformer.enhance(x, TF)
                tf_s = time.perf_counter() - t1
                np.save(tf_path, tf.astype(np.float32))
            ttf.append(tf_s)
        for c, ms in nets.items():
            t2 = time.perf_counter()
            cc = cands + [tf] if ms[0].k == 4 else cands
            y = postfilt.enhance(ms[0], x, cc) if len(ms) == 1 else postfilt.enhance_ens(ms, x, cc)
            pk = float(np.max(np.abs(y)))
            if pk > 0:
                y = y * (OUT_PEAK / pk)
            tp[c].append(time.perf_counter() - t2)
            tmp = outs[c] / (name + ".part")
            pcm, ncl = to_pcm16(y)  # main.py's writer (round(y * 32768)), so outputs equal main.py's bytes
            assert ncl == 0, f"{c} {name}: {ncl} clipped samples"
            sf.write(str(tmp), pcm, 16000, subtype="PCM_16", format="WAV")
            tmp.replace(outs[c] / name)
            with open(outs[c].parent / f"{sub}_timing.csv", "a", encoding="utf-8") as f:
                f.write(f"{name},{tz[-1]:.4f},{tf_s:.4f},{tp[c][-1]:.4f}\n")
    left = sum(not all((outs[c] / Path(p).name).is_file() for c in a.cands) for p in df.noisy_path)
    print(f"r2k4 {sub}: {done} files this run, {left} left of {len(df)}; wall s/file z11a "
          f"{np.mean(tz) if tz else 0:.3f}, tfloco {np.mean([t for t in ttf if t > 0]) if any(ttf) else 0:.3f}, "
          + ", ".join(f"{c} {np.mean(v) if v else 0:.3f}" for c, v in tp.items()) + f" ({a.threads} threads)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
