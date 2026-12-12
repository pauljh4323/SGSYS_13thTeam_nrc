"""exp/r2-gate3: P2-ens, P3a, P3b outputs on one eval split, z11a computed once per file.

Same calls as scripts/gen/r2_post_infer.py (z11a in-process float, cached 16-bit MP-SENet DNS / ZipEnhancer outputs,
postfilt.enhance for one net, postfilt.enhance_ens for the 5-net P2-ens, 16-bit output), only shared across candidates.
Outputs: outputs/r2g3_<cand>/<split>[_gain<g>dB]/ ; per-file timing outputs/r2g3_<cand>/<sub>_timing.csv
(z11a s, post-filter s). Resumable: a file is skipped when every candidate's output exists. --limit N = chunked run.
Run (env nrc): python scripts/gen/r2_gate3_infer.py --split S [--gain G] [--limit 40] [--cands p2ens p3a p3b]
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
from r2_post_infer import EXT, Z11A  # noqa: E402

CK = "outputs/ckpt/{}/best.pt"
CANDS = {"p2": ["post_p2"],
         "p2ens": ["post_p2", "post_p2_s1", "post_p2_s3", "post_p2_s4", "post_p2_s5"],  # rule fb938ce: equal weights
         "p3a": ["post_p3a"], "p3b": ["post_p3b"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--cands", nargs="+", default=["p2ens", "p3a", "p3b"], choices=list(CANDS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    nets = {c: [postfilt.load(REPO / CK.format(d)) for d in CANDS[c]] for c in a.cands}
    assert {m.k for ms in nets.values() for m in ms} == {3}
    root, df = split_files(a.split)
    sub = a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB"
    outs = {c: REPO / "outputs" / f"r2g3_{c}" / sub for c in a.cands}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    g = 1.0 if a.gain is None else 10 ** (a.gain / 20)
    done, tz = 0, []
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
        for c, ms in nets.items():
            t1 = time.perf_counter()
            y = postfilt.enhance(ms[0], x, cands) if len(ms) == 1 else postfilt.enhance_ens(ms, x, cands)
            tp[c].append(time.perf_counter() - t1)
            tmp = outs[c] / (name + ".part")
            sf.write(str(tmp), y, 16000, subtype="PCM_16", format="WAV")
            tmp.replace(outs[c] / name)
            with open(outs[c].parent / f"{sub}_timing.csv", "a", encoding="utf-8") as f:
                f.write(f"{name},{tz[-1]:.4f},{tp[c][-1]:.4f}\n")
    left = sum(not all((outs[c] / Path(p).name).is_file() for c in a.cands) for p in df.noisy_path)
    print(f"r2g3 {sub}: {done} files this run, {left} left of {len(df)}; wall s/file z11a "
          f"{np.mean(tz) if tz else 0:.3f}, " + ", ".join(f"{c} {np.mean(v) if v else 0:.3f}" for c, v in tp.items())
          + f" ({a.threads} threads)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
