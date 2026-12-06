"""main.py robustness (fix/r2-robust): output keeps name, sample rate, channels, length and subtype;
16-bit PCM inputs stay on the original write path; bad files are copied through; nothing extra.

Run: python tests/test_main_robust.py   (also collected by pytest if installed). CPU, no data, no weights.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import main as M  # noqa: E402
from nrc.io import write_wav_pcm16  # noqa: E402


def stub(x, sr):  # stand-in for the model: any deterministic float map
    return 0.5 * np.asarray(x) + 0.01


def sig(n, seed=0):
    return 0.3 * np.random.default_rng(seed).uniform(-1, 1, n)


def test_format_preserved():
    for subtype in ("PCM_16", "PCM_24", "PCM_32", "PCM_U8", "FLOAT", "DOUBLE"):
        for sr, n_ch, n in ((16000, 1, 48000), (16000, 2, 48000), (8000, 1, 23999), (48000, 1, 144000),
                            (16000, 1, 8000)):
            with tempfile.TemporaryDirectory() as d:
                tmp_path = Path(d)
                x = sig(n) if n_ch == 1 else np.stack([sig(n), sig(n, 1)], 1)
                src, dst = tmp_path / "in.wav", tmp_path / "out" / "in.wav"
                sf.write(str(src), x, sr, subtype=subtype)
                M.enhance_file(stub, src, dst)
                a, b = sf.info(str(src)), sf.info(str(dst))
                key = (subtype, sr, n_ch, n)
                got = (b.samplerate, b.channels, b.frames, b.subtype)
                assert got == (a.samplerate, a.channels, a.frames, a.subtype), key
                y, _ = sf.read(str(dst))
                assert np.isfinite(y).all(), key


def test_pcm16_mono_path_unchanged():
    with tempfile.TemporaryDirectory() as d:
        _test_pcm16_mono_path_unchanged(Path(d))


def _test_pcm16_mono_path_unchanged(tmp_path):
    """16 kHz mono PCM_16 -> byte-identical to the pre-fix write (write_wav_pcm16 of the method output)."""
    x = sig(48000)
    src = tmp_path / "a.wav"
    sf.write(str(src), x, 16000, subtype="PCM_16")
    M.enhance_file(stub, src, tmp_path / "new.wav")
    xr, _ = sf.read(str(src), dtype="float64")
    write_wav_pcm16(tmp_path / "old.wav", stub(xr, 16000), 16000)
    assert (tmp_path / "new.wav").read_bytes() == (tmp_path / "old.wav").read_bytes()


def test_overrange_clipped_not_wrapped():
    with tempfile.TemporaryDirectory() as d:
        _test_overrange_clipped_not_wrapped(Path(d))


def _test_overrange_clipped_not_wrapped(tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(str(src), sig(16000), 16000, subtype="PCM_24")
    n_clip = M.enhance_file(lambda x, sr: 10 * np.asarray(x), src, dst)
    y, _ = sf.read(str(dst))
    assert n_clip > 0 and np.abs(y).max() <= 1.0
    assert np.all(np.sign(y[np.abs(y) > 0.9]) == np.sign(sig(16000)[np.abs(y) > 0.9]))


def test_main_batch():
    with tempfile.TemporaryDirectory() as d:
        _test_main_batch(Path(d))


def _test_main_batch(tmp_path):
    inp, out = tmp_path / "input", tmp_path / "output"
    (inp / "sub").mkdir(parents=True)
    sf.write(str(inp / "a.wav"), sig(48000), 16000, subtype="PCM_16")
    sf.write(str(inp / "B.WAV"), sig(48000), 16000, subtype="FLOAT")
    sf.write(str(inp / "sub" / "c.wav"), sig(48000), 16000, subtype="PCM_24")
    sf.write(str(inp / "empty.wav"), np.zeros(0), 16000, subtype="PCM_16")
    (inp / "corrupt.wav").write_bytes(b"RIFFxxnot a wav")
    (inp / "notes.txt").write_text("x", encoding="utf-8")
    orig, M.load_method = M.load_method, (lambda path: stub)
    try:
        assert M.main(["--input", str(inp), "--output", str(out)]) == 0
    finally:
        M.load_method = orig
    got = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert got == ["B.WAV", "a.wav", "corrupt.wav", "empty.wav", "sub/c.wav"]
    assert (out / "corrupt.wav").read_bytes() == (inp / "corrupt.wav").read_bytes()
    assert (out / "empty.wav").read_bytes() == (inp / "empty.wav").read_bytes()
    assert sf.info(str(out / "B.WAV")).subtype == "FLOAT"
    assert sf.info(str(out / "sub" / "c.wav")).subtype == "PCM_24"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
