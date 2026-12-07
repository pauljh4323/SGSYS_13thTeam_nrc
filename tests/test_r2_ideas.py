"""exp/r2-ideas A4: gru_mask hf_shelf option (CPU, needs weights/gru_v8p2z11a.pt, no data).

Run: python tests/test_r2_ideas.py   (also collected by pytest if installed).
- default off: hf_shelf_db = 0 (any hf_shelf_hz) gives exactly the output of the submission params (bit-identical).
- shelf on: same length and sample rate assumptions; the FIR is symmetric (zero phase) and its response is 0 dB below
  f0 - 500 Hz and the requested gain at and above f0 (within 0.2 dB); the peak cap 0.99 still holds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nrc.methods.gru_mask import apply_hf_shelf, enhance, hf_shelf_fir  # noqa: E402

PARAMS = dict(weights="weights/gru_v8p2z11a.pt", device="cpu", level_norm=True, level_mode="rms_norm",
              target_rms=0.079130)


def _noisy(n=48000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    return 0.1 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(n)


def test_default_off_bit_identical():
    x = _noisy()
    y0 = enhance(x, 16000, **PARAMS)
    for hz in (3500.0, 5000.0):
        y1 = enhance(x, 16000, **PARAMS, hf_shelf_db=0.0, hf_shelf_hz=hz)
        assert np.array_equal(y0, y1)


def test_shelf_on():
    x = _noisy(seed=1)
    for hz in (3500.0, 5000.0):
        for g in (-3.0, -6.0, -10.0):
            y = enhance(x, 16000, **PARAMS, hf_shelf_db=g, hf_shelf_hz=hz)
            assert y.shape == x.shape and np.max(np.abs(y)) <= 0.99 + 1e-12
            h = hf_shelf_fir(16000, hz, g)
            assert h.size % 2 == 1 and np.allclose(h, h[::-1])
            fr = np.fft.rfftfreq(8192, 1 / 16000)
            db = 20 * np.log10(np.abs(np.fft.rfft(h, 8192)))
            assert np.all(np.abs(db[fr <= hz - 600]) < 0.2)
            assert np.all(np.abs(db[fr >= hz + 100] - g) < 0.2)
    z = np.zeros(16000)
    assert apply_hf_shelf(z, 16000, 5000.0, 0.0) is z


if __name__ == "__main__":
    test_default_off_bit_identical()
    test_shelf_on()
    print("test_r2_ideas: 2 tests passed")
