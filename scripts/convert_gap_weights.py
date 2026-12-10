"""GAP-URGENet Predictor.pt (HF Xiaobin-Rong/gap-urgenet @ f1916ff) -> weights/gap_predictor_fp16.pt (exp/r2-gap).

convert: load the release checkpoint with weights_only=True, check cfg == nrc.ext.gap.CONFIG and a strict key match
         (upstream loads with strict=False), save {name: tensor.half()} as a plain state_dict; print sha256 of both files,
         size, params, max |w16 - w32| and the max relative weight error; re-load the fp16 file with weights_only=True.
check:   first N validation files (manifest order), one process, torch threads T: fp32 (release) and fp16 (converted)
         models on the same input; max |y16 - y32| per file; both outputs written as 16-bit wavs (ext_infer write) to
         outputs/ext_gap/fpcheck_{fp32,fp16}/ for eval.py --pred-dir --subset-free scoring; wall seconds per file for
         the fp16 model alone (model load excluded) -> logs/r2_gap/fpcheck.csv.
Run: python scripts/convert_gap_weights.py convert --src data_ext/gap_urgenet/hf/Predictor.pt
     python scripts/convert_gap_weights.py check --src data_ext/gap_urgenet/hf/Predictor.pt --n 20 --threads 4
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nrc import ext  # noqa: E402,F401
from nrc.ext import gap  # noqa: E402
from nrc.ext.mpsenet import quantize_like_ext_infer  # noqa: E402
from nrc.io import load_manifest, read_row, resolve_data_root, split_root  # noqa: E402

DST = ROOT / "weights" / "gap_predictor_fp16.pt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def release_state(src: Path) -> dict:
    ck = torch.load(str(src), map_location="cpu", weights_only=True)
    assert set(ck) == {"model", "cfg"}, set(ck)
    assert dict(ck["cfg"]) == gap.CONFIG, ck["cfg"]
    return ck["model"]


def convert(a):
    src = Path(a.src)
    st = release_state(src)
    ref = gap.build().state_dict()
    missing, unexpected = sorted(set(ref) - set(st)), sorted(set(st) - set(ref))
    print(f"src {src.name}: sha256 {sha256(src)}, {src.stat().st_size} bytes, {len(st)} tensors, "
          f"{sum(v.numel() for v in st.values())} params; missing {missing}, unexpected {unexpected}")
    assert not missing and not unexpected
    half = {k: v.detach().to(torch.float16).contiguous() for k, v in st.items()}
    werr = max(float((half[k].float() - st[k]).abs().max()) for k in st)
    rel = max(float(((half[k].float() - st[k]).abs() / st[k].abs().clamp_min(1e-30)).max())
              for k in st if st[k].abs().min() > 6.1e-5)
    fin = all(torch.isfinite(v).all() for v in half.values())
    rng = max(float(v.abs().max()) for v in st.values())
    torch.save(half, str(DST))
    back = torch.load(str(DST), map_location="cpu", weights_only=True)
    assert all(torch.equal(back[k], half[k]) for k in half)
    gap.load_state(back)
    print(f"dst {DST.relative_to(ROOT)}: sha256 {sha256(DST)}, {DST.stat().st_size} bytes "
          f"({DST.stat().st_size / 2**20:.2f} MiB); finite {fin}; max |w| {rng:.4g}; max |w16 - w32| {werr:.3g}; "
          f"max rel err (|w| >= 6.1e-5) {rel:.3g}; reload weights_only OK, strict load OK")


def check(a):
    torch.set_num_threads(a.threads)
    m32 = gap.load_state(release_state(Path(a.src)))
    m16 = gap.load(DST)
    data = resolve_data_root(None)
    man = load_manifest(data, "validation").head(a.n)
    root = split_root(data, "validation")
    outs = {k: ROOT / "outputs" / "ext_gap" / f"fpcheck_{k}" for k in ("fp32", "fp16")}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs" / "r2_gap" / "fpcheck.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in man.iterrows():
        assert int(r["sample_rate_hz"]) == 16000
        noisy = read_row(root, r, "noisy")
        y32 = gap.run_model(m32, noisy)
        t0 = time.perf_counter()
        y16 = gap.run_model(m16, noisy)
        dt = time.perf_counter() - t0
        name = Path(r["noisy_path"]).name
        for k, y in (("fp32", y32), ("fp16", y16)):
            sf.write(outs[k] / name, (quantize_like_ext_infer(y) * 32768).round().astype(np.int16), 16000,
                     subtype="PCM_16")
        rows.append({"file": name, "n": len(noisy), "max_abs_diff": float(np.max(np.abs(y16 - y32))),
                     "rms_y32": float(np.sqrt(np.mean(y32 ** 2))), "sec_fp16": round(dt, 3),
                     "tail128_zero": bool(np.all(y16[-128:] == 0))})
        print(rows[-1], flush=True)
    with open(log, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    secs = [x["sec_fp16"] for x in rows]
    print(f"{len(rows)} files, threads {a.threads}: max |y16 - y32| {max(x['max_abs_diff'] for x in rows):.3g}; "
          f"fp16 model s/file mean {np.mean(secs):.2f} (median {np.median(secs):.2f}, first {secs[0]:.2f}); "
          f"files with zero last 128 samples {sum(x['tail128_zero'] for x in rows)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["convert", "check"])
    p.add_argument("--src", default="data_ext/gap_urgenet/hf/Predictor.pt")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    a.src = str((ROOT / a.src) if not Path(a.src).is_absolute() else a.src)
    {"convert": convert, "check": check}[a.stage](a)


if __name__ == "__main__":
    main()
