"""Synthetic noise and noise spectral-shape randomisation for ext_mix (exp/r2-aug, gru_v8p2z11a).

Ideas from CHOI JUNYEONG's train_mpsenet_ft.py (_synth_segment / _shape, branch CJY-noise-reduction, commit e1ce987)
and the weak spots in their HISTORY.md (tonal noise); our own kinds and parameter ranges (docs/cjy_review.md).
All randomness comes from the numpy Generator passed in; float64 in and out.

synth_noise(rng, n) -> (noise, kind), kind uniform over SYNTH_KINDS:
  coloured  white noise with a 1/f^b power slope, b ~ U(-1, 2) (blue..white..pink..brown; flat below 50 Hz)
  hum       mains hum f0 in {50, 60} Hz (or U(80, 400) Hz machine hum with p 1/3), 2-12 harmonics with random
            amplitudes U(0.1, 1)/h^U(0, 1) and phases, plus 1-5 % white noise
  beeps     gated tone(s) U(400, 4000) Hz, 1-3 tones, gate rate U(0.5, 6) Hz, duty U(0.2, 0.8)
  sweep     repeating linear or exponential chirp between two random frequencies in [200, 6000] Hz, period U(0.2, 2) s
  siren     sinusoidal FM, centre U(500, 1500) Hz, depth U(100, 700) Hz, rate U(0.2, 4) Hz, 1-3 harmonics
  clicks    U(3, 300) impulses/s, Gaussian amplitudes, exponential decay tau U(0.2, 10) ms, plus 1-2 % white noise
shape_eq(rng, z) -> z filtered by a random smooth EQ: n_bands ~ {3..6} log-spaced centres between 100 and 7000 Hz,
  gains U(-12, 12) dB, linearly interpolated in log frequency (flat beyond the outer centres), zero-phase (FFT).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

SR = 16000
SYNTH_KINDS = ("coloured", "hum", "beeps", "sweep", "siren", "clicks")
EQ_BANDS = (3, 6)
EQ_GAIN_DB = 12.0
EQ_F = (100.0, 7000.0)


def _coloured(rng, n):
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 50.0)
    b = rng.uniform(-1.0, 2.0)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * f ** (-b / 2), n)


def _hum(rng, n, t):
    f0 = float(rng.choice([50.0, 60.0])) if rng.random() < 2 / 3 else rng.uniform(80.0, 400.0)
    decay = rng.uniform(0.0, 1.0)
    z = np.zeros(n)
    for h in range(1, int(rng.integers(2, 13)) + 1):
        if f0 * h >= 7800:
            break
        z += rng.uniform(0.1, 1.0) / h ** decay * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi))
    return z + rng.uniform(0.01, 0.05) * np.std(z) * rng.standard_normal(n)


def _beeps(rng, n, t):
    z = np.zeros(n)
    for _ in range(int(rng.integers(1, 4))):
        rate, duty = rng.uniform(0.5, 6.0), rng.uniform(0.2, 0.8)
        gate = ((t * rate + rng.uniform()) % 1.0 < duty).astype(float)
        z += gate * np.sin(2 * np.pi * rng.uniform(400, 4000) * t + rng.uniform(0, 2 * np.pi))
    return z + 0.005 * rng.standard_normal(n)


def _sweep(rng, n, t):
    f1, f2 = rng.uniform(200, 6000, 2)
    period = rng.uniform(0.2, 2.0)
    u = (t % period) / period                          # 0..1 within each sweep
    if rng.random() < 0.5:
        f = f1 + (f2 - f1) * u                         # linear
    else:
        f = f1 * (f2 / f1) ** u                        # exponential
    return np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.005 * rng.standard_normal(n)


def _siren(rng, n, t):
    fc, depth, rate = rng.uniform(500, 1500), rng.uniform(100, 700), rng.uniform(0.2, 4.0)
    ph = 2 * np.pi * np.cumsum(fc + depth * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))) / SR
    return sum(np.sin(h * ph) / h for h in range(1, int(rng.integers(1, 4)) + 1)) + 0.005 * rng.standard_normal(n)


def _clicks(rng, n):
    k = max(1, int(rng.uniform(3, 300) * n / SR))
    z = np.zeros(n)
    z[rng.integers(0, n, k)] = rng.standard_normal(k)
    tau = rng.uniform(0.2e-3, 10e-3) * SR
    z = fftconvolve(z, np.exp(-np.arange(max(2, int(5 * tau))) / tau))[:n]
    return z + rng.uniform(0.01, 0.02) * (np.std(z) + 1e-9) * rng.standard_normal(n)


def synth_noise(rng: np.random.Generator, n: int) -> tuple[np.ndarray, str]:
    kind = SYNTH_KINDS[int(rng.integers(len(SYNTH_KINDS)))]
    t = np.arange(n) / SR
    z = {"coloured": lambda: _coloured(rng, n), "hum": lambda: _hum(rng, n, t), "beeps": lambda: _beeps(rng, n, t),
         "sweep": lambda: _sweep(rng, n, t), "siren": lambda: _siren(rng, n, t), "clicks": lambda: _clicks(rng, n)}[kind]()
    return np.asarray(z, np.float64), kind


def eq_curve_db(rng: np.random.Generator, freqs: np.ndarray) -> np.ndarray:
    """Random smooth EQ gain (dB) at `freqs` (Hz)."""
    nb = int(rng.integers(EQ_BANDS[0], EQ_BANDS[1] + 1))
    centres = np.geomspace(*EQ_F, nb)
    gains = rng.uniform(-EQ_GAIN_DB, EQ_GAIN_DB, nb)
    return np.interp(np.log(np.maximum(freqs, 1.0)), np.log(centres), gains)


def shape_eq(rng: np.random.Generator, z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    g = 10 ** (eq_curve_db(rng, np.fft.rfftfreq(z.size, 1 / SR)) / 20)
    return np.fft.irfft(np.fft.rfft(z) * g, z.size)


# ---------------------------------------------------------------- B1 stationary coloured noise (exp/r2-z13, gru_v8p2z13a/b)
STAT_COLOURS = {"blue": -1.0, "white": 0.0, "pink": 1.0, "brown": 2.0}
STAT_BETA = (-1.0, 2.0)
STAT_MOD_DB = 3.0
STAT_MOD_HZ = (0.2, 2.0)
STAT_F_LO = 50.0


def coloured_psd_noise(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    """Gaussian noise with power spectrum ~ 1/f^beta (flat below STAT_F_LO), unit RMS."""
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), STAT_F_LO)
    z = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * f ** (-beta / 2), n)
    return z / (np.sqrt(np.mean(z ** 2)) + 1e-12)


def slow_gain(rng: np.random.Generator, n: int, depth_db: float, rate_hz: float) -> np.ndarray:
    """Linear gain 10^(depth_db sin(2 pi rate t + phi) / 20): slowly time-varying within +-depth_db."""
    t = np.arange(n) / SR
    return 10 ** (depth_db * np.sin(2 * np.pi * rate_hz * t + rng.uniform(0, 2 * np.pi)) / 20)


def stationary_noise(rng: np.random.Generator, n: int) -> tuple[np.ndarray, dict]:
    """B1: white / pink / brown / blue (p 0.5, one of the four uniformly) or a random tilt 1/f^beta, beta ~ U(-1, 2)
    (p 0.5); then a slow gain depth ~ U(0, 3) dB at U(0.2, 2) Hz. Unit RMS before the gain. Returns (noise, params)."""
    if rng.random() < 0.5:
        colour = list(STAT_COLOURS)[int(rng.integers(len(STAT_COLOURS)))]
        beta = STAT_COLOURS[colour]
    else:
        colour, beta = "tilt", float(rng.uniform(*STAT_BETA))
    depth, rate = float(rng.uniform(0.0, STAT_MOD_DB)), float(rng.uniform(*STAT_MOD_HZ))
    z = coloured_psd_noise(rng, n, beta) * slow_gain(rng, n, depth, rate)
    return z, {"colour": colour, "beta": beta, "mod_db": depth, "mod_hz": rate}
