"""exp/r2-gap: GAP-URGENet Predictor (nrc.ext.gap, weights/gap_predictor_fp16.pt) zero-shot on a set of noisy files.

Input (one of):
  --npz F    a package npz with arrays names (noisy file names) and noisy (int16, rows of equal length), as written by
             scripts/gen/build_gap_package.py (Colab; no challenge-data paths needed);
  --split S  a local split (nrc.io manifest; noisy files from the data root / data/gen/<S>).
Output: OUT/<noisy name> 16-bit PCM 16 kHz, same length (ext_infer write: round(y * 32768), whole-file rescale to
peak 0.99 if it would clip), OUT/../<tag>_timing.csv (model seconds per file, device, threads). Existing outputs are
skipped (resumable). Fails loud: non-finite output, wrong length or an all-zero last 128 samples raise.
--check REFDIR: after the run, compare every output that also exists in REFDIR (e.g. Colab GPU vs local CPU outputs):
  per-file waveform correlation and max |diff| in LSB; asserts min correlation >= 0.995.
Run: python scripts/gen/gap_infer.py --npz /content/nrc_gap/gen_unseen3_dev.npz --out outputs/ext_gap/gen_unseen3_dev --device cuda
     python scripts/gen/gap_infer.py --split validation --limit 20 --out outputs/ext_gap/cpu_validation --threads 4
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nrc.ext import gap  # noqa: E402
from nrc.ext.mpsenet import quantize_like_ext_infer  # noqa: E402

WEIGHTS = ROOT / "weights" / "gap_predictor_fp16.pt"


def items(a):
    """Yield (name, int16 noisy) in order."""
    if a.npz:
        z = np.load(a.npz)
        names, noisy = z["names"], z["noisy"]
        assert noisy.dtype == np.int16 and len(names) == len(noisy), (noisy.dtype, len(names), len(noisy))
        for i in range(len(names)):
            yield str(names[i]), noisy[i]
    else:
        from nrc.io import load_manifest, resolve_data_root, split_root
        data = resolve_data_root(None)
        root = split_root(data, a.split)
        for r in load_manifest(data, a.split).itertuples():
            x, sr = sf.read(str(root / r.noisy_path), dtype="int16")
            assert sr == 16000 and x.ndim == 1, (r.noisy_path, sr, x.shape)
            yield Path(r.noisy_path).name, x


def main() -> int:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz")
    src.add_argument("--split")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--check", default=None)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = gap.load(WEIGHTS).to(a.device)
    tlog = out.parent / f"{out.name}_timing.csv"
    new = not tlog.is_file()
    done = skipped = 0
    with open(tlog, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "seconds", "device", "threads", "torch"])
        for k, (name, x16) in enumerate(items(a)):
            if a.limit is not None and k >= a.limit:
                break
            dst = out / name
            if dst.is_file():
                skipped += 1
                continue
            x = x16.astype(np.float64) / 32768.0
            assert np.any(x != 0), f"{name}: all-zero input"
            if a.device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(a.device)
                y = model(xt, sr=16000).squeeze(0).float().cpu().numpy().astype(np.float64)
            dt = time.perf_counter() - t0
            if not np.all(np.isfinite(y)) or len(y) != len(x):
                raise RuntimeError(f"{name}: non-finite output or length {len(y)} != {len(x)}")
            if np.all(y[-128:] == 0):
                raise RuntimeError(f"{name}: last 128 output samples are zero (istft length fix missing?)")
            q = quantize_like_ext_infer(y)
            tmp = dst.with_suffix(".tmp.wav")
            sf.write(str(tmp), np.round(q * 32768).astype(np.int16), 16000, subtype="PCM_16")
            tmp.replace(dst)
            w.writerow([name, f"{dt:.4f}", a.device, a.threads, torch.__version__])
            f.flush()
            done += 1
            if done % 50 == 0:
                print(f"{done} written ({skipped} skipped)", flush=True)
    print(f"{out}: {done} written, {skipped} skipped (existing)")
    if a.check:
        ref = Path(a.check)
        cs, lsb = [], []
        for r in sorted(ref.glob("*.wav")):
            o = out / r.name
            if not o.is_file():
                continue
            y1, _ = sf.read(str(o), dtype="int16")
            y0, _ = sf.read(str(r), dtype="int16")
            cs.append(float(np.corrcoef(y1.astype(np.float64), y0.astype(np.float64))[0, 1]))
            lsb.append(int(np.max(np.abs(y1.astype(np.int32) - y0.astype(np.int32)))))
        assert cs, f"no common files with {ref}"
        print(f"check vs {ref}: {len(cs)} files, min corr {min(cs):.6f}, median corr {np.median(cs):.6f}, "
              f"max |diff| {max(lsb)} LSB")
        assert min(cs) >= 0.995, "device check failed (corr < 0.995)"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
