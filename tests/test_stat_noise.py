"""exp/r2-z13 B1: stationary coloured noise (nrc.data.synth.stationary_noise) and ext_mix p_stat (CPU, no data).

Run: python tests/test_stat_noise.py   (also collected by pytest if installed).
Checks: spectral slope of 1/f^beta noise, unit level and the +-3 dB slow-gain envelope, seeding, the ext_mix mixture
SNR / level / mode rates with p_stat, and that p_stat 0 leaves the z11a batch stream bit-identical.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "tests")]
from nrc.data.extpool import ExtPool  # noqa: E402
from nrc.data.synth import SR, coloured_psd_noise, slow_gain, stationary_noise  # noqa: E402
from test_ext_mix import L, TARGET, _data, _package, _snr  # noqa: E402


def _slope(z):
    """Fitted log10 PSD vs log10 f slope over 100 Hz - 7 kHz (Welch-like average of 1 s rfft frames)."""
    fr = z[: z.size // SR * SR].reshape(-1, SR)
    p = np.mean(np.abs(np.fft.rfft(fr * np.hanning(SR), axis=1)) ** 2, axis=0)
    f = np.fft.rfftfreq(SR, 1 / SR)
    k = (f >= 100) & (f <= 7000)
    return np.polyfit(np.log10(f[k]), np.log10(p[k]), 1)[0]


def test_spectral_slope():
    rng = np.random.default_rng(0)
    for beta in (-1.0, 0.0, 1.0, 2.0, 0.37, 1.6):
        z = coloured_psd_noise(rng, 10 * SR, beta)
        s = _slope(z)
        assert abs(s + beta) < 0.1, (beta, s)          # power ~ f^-beta
        assert abs(np.sqrt(np.mean(z ** 2)) - 1.0) < 1e-9


def test_slow_gain_envelope():
    rng = np.random.default_rng(1)
    for depth, rate in ((3.0, 0.2), (3.0, 2.0), (1.5, 0.7)):
        g_db = 20 * np.log10(slow_gain(rng, 3 * SR, depth, rate))
        assert g_db.max() <= depth + 1e-9 and g_db.min() >= -depth - 1e-9
        if rate >= 0.5:                                # >= 1.5 periods in 3 s: full swing reached
            assert g_db.max() > depth - 0.05 and g_db.min() < -depth + 0.05
        # slowly varying: largest sample-to-sample change far below 0.01 dB
        assert np.max(np.abs(np.diff(g_db))) < 2 * np.pi * rate * depth / SR + 1e-9


def test_stationary_noise_params_and_seed():
    rng = np.random.default_rng(2)
    colours = []
    for _ in range(400):
        z, p = stationary_noise(rng, L)
        assert z.shape == (L,) and np.isfinite(z).all()
        assert -1.0 <= p["beta"] <= 2.0 and 0.0 <= p["mod_db"] <= 3.0 and 0.2 <= p["mod_hz"] <= 2.0
        lvl = 10 * np.log10(np.mean(z ** 2))
        assert abs(lvl) < 3.0 + 0.5, (lvl, p)           # unit RMS before a gain within +-3 dB
        colours.append(p["colour"])
    assert 160 <= colours.count("tilt") <= 240
    assert all(colours.count(c) >= 25 for c in ("white", "pink", "brown", "blue"))
    a, pa = stationary_noise(np.random.default_rng(7), L)
    b, pb = stationary_noise(np.random.default_rng(7), L)
    assert np.array_equal(a, b) and pa == pb


def test_ext_mix_p_stat():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        data = _data(pool, p_stat=0.15)
        rng = np.random.default_rng(0)
        modes = []
        for _ in range(400):
            info = {}
            c, m = data.sample(rng, info)
            assert abs(_snr(c, m) - info["snr_db"]) < 0.1, (_snr(c, m), info)
            assert abs(np.sqrt(np.mean(m.astype(np.float64) ** 2)) - TARGET) < 1e-5
            if info["stat"] is not None:
                assert -5 <= info["snr_db"] <= 15
                modes.append(info["stat"]["mode"])
                if info["stat"]["mode"] == "add":
                    assert -10 <= info["stat"]["rel_db"] <= 0
            else:
                assert -10 <= info["snr_db"] <= 20
        assert 35 <= len(modes) <= 85, len(modes)       # ~60 of 400
        assert modes.count("replace") >= 10 and modes.count("add") >= 10
        # replace: the noise is exactly the stationary noise -> its slope is close to -beta
        rng = np.random.default_rng(11)
        d1 = _data(pool, p_stat=1.0, stat_p_replace=1.0)
        for _ in range(5):
            info = {}
            c, m = d1.sample(rng, info)
            n = m.astype(np.float64) - c.astype(np.float64)
            assert info["stat"]["mode"] == "replace"
            if info["stat"]["mod_db"] < 1.0:
                assert abs(_slope(np.tile(n, 4)) + info["stat"]["beta"]) < 0.35, info["stat"]


def test_p_stat_zero_keeps_stream():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        a = _data(pool, p_syn=0.15, p_shape=0.5).batch(np.random.default_rng(3), 16)
        b = _data(pool, p_syn=0.15, p_shape=0.5, p_stat=0.0).batch(np.random.default_rng(3), 16)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        for bad in ({"p_stat": 1.5}, {"stat_snr_db": (15, -5)}):
            try:
                _data(pool, **bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
