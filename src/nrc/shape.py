"""Fixed "PESQ shaping" output filter (exp/r2-shape, docs/experiments/r2_shape.md).

Idea source: team 4 public repo (fixed shaping after their enhancer). Own implementation of the same formula:

  1. STFT gain (scipy.signal.stft, Hann 512 / hop 128, 16 kHz), applied to every frame:
       g(f) = max(1 / sqrt(1 + (hp / max(f, 1))^(2 * hp_order)), 10^(floor_db / 20))      (if hp)
       g(f) *= 10^(e(f) / 20), e = 8-band EQ in dB, interpolated linearly in log f between the
               log band centres sqrt(max(lo, 60) * hi) of EQ_EDGES (flat outside them)  (if eq_db)
  2. Shelf: low = zero-phase Butterworth low-pass (order shelf_order, cut Hz, sosfiltfilt);
       y = low + 10^(-depth / 20) * (y - low)                                                (if cut)

Linear and time-invariant apart from the STFT edge handling; no learned parameters, scipy only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import signal

SR = 16000
N_FFT, HOP = 512, 128
EQ_EDGES = (0.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2500.0, 4000.0, 8000.0)


@dataclass(frozen=True)
class ShapeConfig:
    hp: float = 400.0            # high-pass corner (Hz) of the STFT gain; 0 = no high-pass / floor
    hp_order: int = 6
    floor_db: float = -20.0      # lowest STFT gain of the high-pass
    cut: float = 625.0           # shelf low-pass cut (Hz); 0 = no shelf
    depth: float = 29.0          # attenuation (dB) of everything above the cut
    shelf_order: int = 10
    eq_db: tuple | None = field(default=None)  # 8 band gains (dB) on EQ_EDGES, or None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["eq_db"] = None if self.eq_db is None else list(self.eq_db)
        return d


# Team 4's two published settings (their 3rd submission's "default" and their tuned "A+B").
TEAM4_DEFAULT = ShapeConfig()
TEAM4_TUNED = ShapeConfig(floor_db=-25.0, cut=750.0, depth=25.0, eq_db=(2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0))


def stft_gain(freqs: np.ndarray, cfg: ShapeConfig) -> np.ndarray:
    """Real gain per STFT bin (step 1)."""
    f = np.maximum(np.asarray(freqs, np.float64), 1.0)
    g = np.ones_like(f)
    if cfg.hp:
        g = np.maximum((1.0 + (cfg.hp / f) ** (2 * cfg.hp_order)) ** -0.5, 10.0 ** (cfg.floor_db / 20.0))
    if cfg.eq_db is not None and np.any(np.abs(np.asarray(cfg.eq_db, np.float64)) > 1e-9):
        lo, hi = np.asarray(EQ_EDGES[:-1]), np.asarray(EQ_EDGES[1:])
        log_centres = 0.5 * (np.log(np.maximum(lo, 60.0)) + np.log(hi))
        g = g * 10.0 ** (np.interp(np.log(f), log_centres, np.asarray(cfg.eq_db, np.float64)) / 20.0)
    return g


def _apply_gain(y: np.ndarray, cfg: ShapeConfig) -> np.ndarray:
    freqs, _, spec = signal.stft(y, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)
    _, out = signal.istft(spec * stft_gain(freqs, cfg)[:, None], SR, nperseg=N_FFT, noverlap=N_FFT - HOP)
    n = y.size
    return out[:n] if out.size >= n else np.pad(out, (0, n - out.size))


def _apply_shelf(y: np.ndarray, cfg: ShapeConfig) -> np.ndarray:
    sos = signal.butter(int(cfg.shelf_order), cfg.cut, btype="lowpass", fs=SR, output="sos")
    low = signal.sosfiltfilt(sos, y)
    return low + 10.0 ** (-cfg.depth / 20.0) * (y - low)


def shape(y, cfg: ShapeConfig = TEAM4_DEFAULT) -> np.ndarray:
    """16 kHz mono waveform -> shaped waveform of the same length (float64). No level change in the passband."""
    y = np.asarray(y, np.float64)
    if y.size == 0:
        return y.copy()
    if cfg.hp or cfg.eq_db is not None:
        y = _apply_gain(y, cfg)
    if cfg.cut:
        y = _apply_shelf(y, cfg)
    return y


def config_from_dict(d: dict | None) -> ShapeConfig:
    d = dict(d or {})
    if d.get("eq_db") is not None:
        d["eq_db"] = tuple(float(v) for v in d["eq_db"])
    return ShapeConfig(**d)


def config_name(cfg: ShapeConfig) -> str:
    """Short id, e.g. hp400_f-20_c625_d29 (+ _eq2-0-2-0-0-0-0-2)."""
    s = f"hp{cfg.hp:g}_f{cfg.floor_db:g}_c{cfg.cut:g}_d{cfg.depth:g}"
    if cfg.hp_order != 6 or cfg.shelf_order != 10:
        s += f"_o{cfg.hp_order}-{cfg.shelf_order}"
    if cfg.eq_db is not None:
        s += "_eq" + "-".join(f"{v:g}" for v in cfg.eq_db)
    return s
