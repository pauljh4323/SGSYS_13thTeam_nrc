"""Robustness check for a submission main.py (docs/robustness_check.md): build an input/ folder of edge
cases (lengths, silence, DC, levels, int24 / float32 / uint8, stereo, 8 / 48 kHz, .WAV, subfolder, empty and
corrupt .wav, a non-WAV file), run main.py on it in a subprocess, and check output/: same names, sample rate,
channels, frame count and subtype, finite samples, nothing extra.

    python scripts/robust_check.py [--repo <repo or submission clone>] [--python <interpreter>]
                                   [--src <16 kHz mono noisy wav>] [--work logs/robust_check]

Prints one row per case: name | case | PASS/FAIL | detail.  Always exits 0 (report only).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def build(src: Path, inp: Path) -> dict:
    x, sr = sf.read(str(src), dtype="float64")
    assert sr == 16000 and x.ndim == 1
    rng = np.random.default_rng(0)

    def seg(n):  # tile the noisy speech to any length
        reps = int(np.ceil(n / x.size))
        return np.tile(x, reps)[:n]

    cases = {}

    def put(name, y, sr_, subtype, note):
        p = inp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), y, sr_, subtype=subtype)
        cases[name] = note

    for sec in (0.5, 2.9, 3.0, 3.1, 10.0):
        put(f"len_{sec:g}s.wav", seg(int(sec * 16000)), 16000, "PCM_16", f"{sec} s")
    put("silence.wav", np.zeros(48000), 16000, "PCM_16", "all zeros")
    put("dc_offset.wav", np.clip(seg(48000) + 0.3, -1, 1), 16000, "PCM_16", "+0.3 DC")
    y = seg(48000); y = y / np.abs(y).max() * 0.999
    put("near_full_scale.wav", y, 16000, "PCM_16", "peak -0.01 dBFS")
    put("clipped.wav", np.clip(y * 4, -1, 1), 16000, "PCM_16", "x4 hard clipped")
    y = seg(48000); y = y / np.sqrt(np.mean(y ** 2)) * 10 ** (-45 / 20)
    put("minus45dbfs.wav", y, 16000, "PCM_16", "RMS -45 dBFS")
    put("int24.wav", seg(48000), 16000, "PCM_24", "PCM_24")
    put("float32.wav", seg(48000).astype(np.float32), 16000, "FLOAT", "FLOAT")
    s = seg(48000)
    put("stereo.wav", np.stack([s, 0.5 * s + 0.01 * rng.standard_normal(s.size)], 1), 16000, "PCM_16", "2 ch")
    put("sr8k.wav", resample_poly(seg(48000), 1, 2), 8000, "PCM_16", "8 kHz 3 s")
    put("sr48k.wav", resample_poly(seg(48000), 3, 1), 48000, "PCM_16", "48 kHz 3 s")
    put("UPPER.WAV", seg(48000), 16000, "PCM_16", "uppercase ext")
    put("sub/in_subfolder.wav", seg(48000), 16000, "PCM_16", "subfolder")
    put("normal.wav", seg(48000), 16000, "PCM_16", "reference 16k mono 3 s")
    put("uint8.wav", seg(48000), 16000, "PCM_U8", "PCM_U8")
    put("empty.wav", np.zeros(0), 16000, "PCM_16", "0 samples")
    (inp / "corrupt.wav").write_bytes(b"RIFFxxgarbage not a wav")
    cases["corrupt.wav"] = "unreadable .wav: copy through"
    (inp / "notes.txt").write_text("not audio\n", encoding="utf-8")
    cases["notes.txt"] = "non-WAV: must not appear in output"
    return cases


def check(inp: Path, out: Path, cases: dict) -> list:
    rows = []
    out_files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    expected = {n for n in cases if n.lower().endswith(".wav")}
    for name, note in cases.items():
        if not name.lower().endswith(".wav"):
            rows.append((name, note, "PASS" if name not in out_files else "FAIL", "absent" if name not in out_files else "present"))
            continue
        if name not in out_files:
            rows.append((name, note, "FAIL", "missing output"))
            continue
        if name == "corrupt.wav":
            same = (inp / name).read_bytes() == (out / name).read_bytes()
            rows.append((name, note, "PASS" if same else "FAIL", "byte copy" if same else "differs"))
            continue
        ii, io_ = sf.info(str(inp / name)), sf.info(str(out / name))
        y, _ = sf.read(str(out / name), dtype="float64", always_2d=True)
        x, _ = sf.read(str(inp / name), dtype="float64", always_2d=True)
        probs = []
        if io_.samplerate != ii.samplerate: probs.append(f"sr {io_.samplerate}!={ii.samplerate}")
        if io_.channels != ii.channels: probs.append(f"ch {io_.channels}!={ii.channels}")
        if io_.frames != ii.frames: probs.append(f"n {io_.frames}!={ii.frames}")
        if io_.subtype != ii.subtype: probs.append(f"subtype {io_.subtype}!={ii.subtype}")
        if not np.isfinite(y).all(): probs.append("non-finite")
        peak = float(np.abs(y).max()) if y.size else 0.0
        passthru = y.shape == x.shape and np.allclose(y, x, atol=1e-2 if ii.subtype == "PCM_U8" else 1e-4)
        rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
        detail = f"peak {peak:.3f} rms {rms:.4f}" + (" PASSTHROUGH" if passthru else "")
        rows.append((name, note, "FAIL" if probs else "PASS", "; ".join(probs + [detail])))
    extra = out_files - set(cases)
    rows.append(("(extra files)", "nothing else in output/", "FAIL" if extra else "PASS", ", ".join(sorted(extra)) or "none"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parents[1]
    ap.add_argument("--repo", default=str(here))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--src", default=str(here / "data" / "noise_reduction_challenge" / "validation" / "noisy"
                                         / "speaker015_utt01_seg0001_noisy.wav"))
    ap.add_argument("--work", default=str(here / "logs" / "robust_check"))
    a = ap.parse_args()
    work = Path(a.work); shutil.rmtree(work, ignore_errors=True)
    inp, out = work / "input", work / "output"
    cases = build(Path(a.src), inp)
    r = subprocess.run([a.python, str(Path(a.repo) / "main.py"), "--input", str(inp), "--output", str(out)],
                       capture_output=True, text=True, cwd=str(work))
    print("exit", r.returncode); print(r.stdout[-2000:]); print(r.stderr[-4000:])
    for row in check(inp, out, cases):
        print(" | ".join(row))


if __name__ == "__main__":
    main()
