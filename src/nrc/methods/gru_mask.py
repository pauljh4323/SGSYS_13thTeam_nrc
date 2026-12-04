"""BiGRU magnitude-mask inference (CPU). Weights from scripts/train.py (best.pt format)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..io import REPO_ROOT, as_waveform

_MODELS: dict = {}

FRAME = 512             # 32 ms at 16 kHz, for the "active" level measure
SILENCE_DBFS = -80.0    # at or below this measured level the input is left unscaled (g = 0)
TARGET_DBFS = {"active": -19.60, "rms": -22.03}  # train-split noisy medians (scripts/level_stats.py)
RANGE_DBFS = {"active": (-27.88, -15.27), "rms": (-30.58, -17.25)}  # train-split p5 / p95
RMS_EPS = 1e-6          # rms_norm: denominator floor (-120 dBFS)
LINE_CAP_MODES = ("off", "always", "lowspeech")
OUT_PEAK = 0.99         # rms_norm: output peak cap (whole output scaled down if exceeded)


def measure_level_dbfs(x, measure: str = "active") -> float:
    """Level in dBFS: "rms" = whole-file RMS; "active" = RMS of the loudest 50% of
    non-overlapping 32 ms frames (a short tail frame is dropped unless it is the only one)."""
    x = np.asarray(x, dtype=np.float64)
    if measure == "rms":
        ms = float(np.mean(x ** 2))
    elif measure == "active":
        n = max(1, x.size // FRAME)
        e = np.mean(x[: n * FRAME].reshape(n, -1) ** 2, axis=1) if x.size >= FRAME else             np.array([np.mean(x ** 2)])
        e = np.sort(e)[::-1]
        ms = float(np.mean(e[: max(1, int(np.ceil(e.size / 2)))]))
    else:
        raise ValueError(f"level_measure must be 'active' or 'rms', got {measure!r}")
    return 10.0 * np.log10(ms) if ms > 0 else -np.inf


def level_gain_db(x, measure: str, target_dbfs: float, max_boost_db: float,
                  max_cut_db: float) -> float:
    """g = clamp(target - measured, -max_cut, +max_boost); 0 for silent / near-silent input."""
    level = measure_level_dbfs(x, measure)
    if not np.isfinite(level) or level <= SILENCE_DBFS:
        return 0.0
    return float(np.clip(target_dbfs - level, -max_cut_db, max_boost_db))


def level_gain_range_db(x, measure: str, lo_dbfs: float, hi_dbfs: float, max_boost_db: float,
                        max_cut_db: float) -> float:
    """Train-range clamp: g = 0 inside [lo, hi], lo - measured below, hi - measured above,
    then clamp(-max_cut, +max_boost); 0 for silent / near-silent input."""
    if lo_dbfs > hi_dbfs:
        raise ValueError(f"lo_dbfs ({lo_dbfs}) > hi_dbfs ({hi_dbfs})")
    level = measure_level_dbfs(x, measure)
    if not np.isfinite(level) or level <= SILENCE_DBFS:
        return 0.0
    if level < lo_dbfs:
        g = lo_dbfs - level
    elif level > hi_dbfs:
        g = hi_dbfs - level
    else:
        return 0.0
    return float(np.clip(g, -max_cut_db, max_boost_db))


def level_gain_range_boost_db(x, measure: str, lo_dbfs: float, hi_dbfs: float, target_dbfs: float,
                              max_boost_db: float, max_cut_db: float) -> float:
    """Asymmetric train-range level: g = 0 inside [lo, hi]; above hi -> hi - measured (cut to the
    edge); below lo -> target - measured (boost to the train median), then clamp(-max_cut,
    +max_boost); 0 for silent / near-silent input."""
    if not lo_dbfs <= target_dbfs <= hi_dbfs:
        raise ValueError(f"need lo_dbfs <= target_dbfs <= hi_dbfs, got {lo_dbfs}, {target_dbfs}, {hi_dbfs}")
    level = measure_level_dbfs(x, measure)
    if not np.isfinite(level) or level <= SILENCE_DBFS:
        return 0.0
    if level < lo_dbfs:
        g = target_dbfs - level
    elif level > hi_dbfs:
        g = hi_dbfs - level
    else:
        return 0.0
    return float(np.clip(g, -max_cut_db, max_boost_db))


HF_SHELF_TAPS = 257      # hf_shelf: odd symmetric FIR (zero phase after centring), 16 ms
HF_SHELF_TRANS_HZ = 500  # hf_shelf: raised-cosine transition (in dB) from f0 - 500 Hz (0 dB) to f0 (full gain)
_SHELF_FIR: dict = {}


def hf_shelf_fir(sr: int, f0_hz: float, gain_db: float, taps: int = HF_SHELF_TAPS) -> np.ndarray:
    """Linear-phase FIR (scipy.signal.firwin2, Hann window): 0 dB below f0 - 500 Hz, gain_db at and above f0."""
    key = (int(sr), float(f0_hz), float(gain_db), int(taps))
    if key not in _SHELF_FIR:
        from scipy.signal import firwin2
        nyq = sr / 2.0
        f = np.linspace(0.0, nyq, 1025)
        t = np.clip((f - (f0_hz - HF_SHELF_TRANS_HZ)) / HF_SHELF_TRANS_HZ, 0.0, 1.0)
        g_db = gain_db * 0.5 * (1.0 - np.cos(np.pi * t))
        _SHELF_FIR[key] = firwin2(int(taps), f / nyq, 10.0 ** (g_db / 20.0), window="hann")
    return _SHELF_FIR[key]


def apply_hf_shelf(y: np.ndarray, sr: int, f0_hz: float, gain_db: float) -> np.ndarray:
    """Zero-phase high-frequency shelf: symmetric FIR centred by np.convolve(mode="same"); length unchanged,
    no other level change. gain_db == 0 returns y itself (bit-identical)."""
    if float(gain_db) == 0.0:
        return y
    return np.convolve(np.asarray(y, dtype=np.float64), hf_shelf_fir(sr, f0_hz, gain_db), mode="same")


def _model(weights: str, device: str):
    path = Path(weights)
    if not path.is_absolute():  # relative to the repo root (dir of main.py), never the cwd
        path = REPO_ROOT / path
    key = (str(path.resolve()), device)
    if key not in _MODELS:
        import torch
        from ..models.gru_mask import load_weights
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        if not path.is_file():
            raise FileNotFoundError(f"gru_mask weights not found: {path}")
        _MODELS[key] = load_weights(path, device)
    return _MODELS[key]


def enhance(noisy, sr: int = 16000, weights: str = "weights/gru_v1.pt", device: str = "cpu",
            level_norm: bool = False, level_measure: str = "active", target_dbfs: float | None = None,
            max_boost_db: float = 30.0, max_cut_db: float = 12.0, level_mode: str = "target",
            lo_dbfs: float | None = None, hi_dbfs: float | None = None, target_rms: float | None = None,
            tta_shifts: int = 1, line_cap: str = "off", line_cap_bins=(21, 22), line_cap_nb=(18, 25),
            line_cap_thr: float = 0.2, hf_shelf_db: float = 0.0, hf_shelf_hz: float = 5000.0):
    """level_norm: scale x by g dB before the model, undo it after.
    level_mode "target": g = clamp(target - level); "range": g moves the level only as far as the
    nearest edge of [lo_dbfs, hi_dbfs] (g = 0 inside it); "range_boost": as "range" above hi, but
    below lo boosts to target_dbfs (train median). All clamped by max_boost/max_cut.
    level_mode "rms_norm": g = target_rms / max(rms(x), RMS_EPS) (whole-file RMS, linear, no clamp;
    target_rms = train noisy median, scripts/rms_target.py); the model runs on g * x and the output is
    returned at that normalised level (no inverse gain), scaled down as a whole if its peak > 0.99.
    tta_shifts K (exp/r2-ext, time-shift TTA after CHOI JUNYEONG's ensemble/mpsenet_infer.py): K = 1 (default) runs the
    model once, unchanged; K > 1 runs K copies delayed by round(k hop / K) samples (k = 0..K-1, spread over one STFT hop)
    in one batch, undoes each delay and averages the K waveforms (before the rms_norm peak cap).
    line_cap (exp/r2-ext, fixed-bin mask leak at ~0.66 kHz, docs/exp_r2_ext.md): "off" (default) runs model(x) unchanged;
    "always" caps the total mask a = m * g in line_cap_bins at the per-frame median of a over bins line_cap_nb[0] ..
    line_cap_nb[1] without line_cap_bins (phase head unchanged); "lowspeech" does so only in frames whose mean m over all
    bins is below line_cap_thr. Not combined with tta_shifts > 1.
    hf_shelf_db / hf_shelf_hz (exp/r2-ideas A4, inference only): hf_shelf_db = 0 (default) is bit-identical; otherwise
    the model output gets a zero-phase linear-phase FIR shelf (apply_hf_shelf: 0 dB below hf_shelf_hz - 500 Hz,
    hf_shelf_db at and above hf_shelf_hz), before the rms_norm peak cap / the inverse level gain."""
    if sr != 16000:
        raise ValueError(f"gru_mask expects 16 kHz input, got {sr}")
    import torch
    x = as_waveform(noisy)
    g = 0.0
    if line_cap not in LINE_CAP_MODES:
        raise ValueError(f"line_cap must be one of {LINE_CAP_MODES}, got {line_cap!r}")
    if line_cap != "off" and int(tta_shifts) > 1:
        raise ValueError("line_cap is not combined with tta_shifts > 1")
    cap = None if line_cap == "off" else (line_cap, tuple(int(b) for b in line_cap_bins),
                                          tuple(int(b) for b in line_cap_nb), float(line_cap_thr))
    if level_norm and level_mode == "rms_norm":
        if target_rms is None or not float(target_rms) > 0:
            raise ValueError(f"level_mode 'rms_norm' needs target_rms > 0, got {target_rms!r}")
        rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
        gain = float(target_rms) / max(rms, RMS_EPS)
        model = _model(weights, device)
        if int(tta_shifts) > 1:
            y = _run_tta(model, (x * gain).astype(np.float32), device, int(tta_shifts))
        else:
            with torch.inference_mode():
                w = torch.from_numpy((x * gain).astype(np.float32))[None].to(device)
                y = (model(w) if cap is None else _forward_capped(model, w, *cap))[0]
            y = y.cpu().double().numpy()
        y = apply_hf_shelf(y, sr, hf_shelf_hz, hf_shelf_db)
        pk = float(np.max(np.abs(y))) if y.size else 0.0
        return y * (OUT_PEAK / pk) if pk > OUT_PEAK else y
    if level_norm:
        if level_measure not in TARGET_DBFS:
            raise ValueError(f"level_measure must be 'active' or 'rms', got {level_measure!r}")
        if level_mode == "target":
            target = TARGET_DBFS[level_measure] if target_dbfs is None else float(target_dbfs)
            g = level_gain_db(x, level_measure, target, max_boost_db, max_cut_db)
        elif level_mode == "range":
            lo = RANGE_DBFS[level_measure][0] if lo_dbfs is None else float(lo_dbfs)
            hi = RANGE_DBFS[level_measure][1] if hi_dbfs is None else float(hi_dbfs)
            g = level_gain_range_db(x, level_measure, lo, hi, max_boost_db, max_cut_db)
        elif level_mode == "range_boost":
            lo = RANGE_DBFS[level_measure][0] if lo_dbfs is None else float(lo_dbfs)
            hi = RANGE_DBFS[level_measure][1] if hi_dbfs is None else float(hi_dbfs)
            target = TARGET_DBFS[level_measure] if target_dbfs is None else float(target_dbfs)
            g = level_gain_range_boost_db(x, level_measure, lo, hi, target, max_boost_db, max_cut_db)
        else:
            raise ValueError(f"level_mode must be 'target', 'range', 'range_boost' or 'rms_norm', got {level_mode!r}")
    scale = 10.0 ** (g / 20.0)  # g = 0 -> scale exactly 1.0 -> bit-identical to level_norm off
    model = _model(weights, device)
    if int(tta_shifts) > 1:
        return apply_hf_shelf(_run_tta(model, (x * scale).astype(np.float32), device, int(tta_shifts)),
                              sr, hf_shelf_hz, hf_shelf_db) / scale
    with torch.inference_mode():
        w = torch.from_numpy((x * scale).astype(np.float32))[None].to(device)
        y = (model(w) if cap is None else _forward_capped(model, w, *cap))[0]
    return apply_hf_shelf(y.cpu().double().numpy(), sr, hf_shelf_hz, hf_shelf_db) / scale


def tta_offsets(hop: int, k: int) -> list[int]:
    """K delays spread over one hop: round(i hop / K), i = 0..K-1 (K=2, hop 128: 0, 64; K=4: 0, 32, 64, 96)."""
    if k < 1:
        raise ValueError(f"tta_shifts must be >= 1, got {k}")
    return [int(round(i * hop / k)) for i in range(k)]


def _run_tta(model, x: np.ndarray, device: str, k: int) -> np.ndarray:
    """Time-shift TTA: delay copy i by s_i samples (zeros in front, zeros after to a common length T + max s),
    one batched forward, take each output's samples [s_i, s_i + T) and average (float64)."""
    import torch
    shifts = tta_offsets(int(model.hop), k)
    t, pad = x.size, max(shifts)
    xb = np.zeros((k, t + pad), np.float32)
    for i, s in enumerate(shifts):
        xb[i, s:s + t] = x
    with torch.inference_mode():
        yb = model(torch.from_numpy(xb).to(device)).cpu().double().numpy()
    return np.mean([yb[i, s:s + t] for i, s in enumerate(shifts)], axis=0)


def line_cap_mask(m, g, bins, nb, mode: str, thr: float):
    """Total mask a = m * g (B, F, T) with a[bins] capped at the per-frame median of a over bins nb[0]..nb[1] minus
    bins (torch.median: lower middle value for an even count); mode "lowspeech" only where mean_F m < thr."""
    import torch
    a = m if g is None else m * g
    ref = [k for k in range(nb[0], nb[1] + 1) if k not in bins]
    med = a[:, ref, :].median(dim=1).values                        # (B, T)
    sel = a[:, list(bins), :]
    capped = torch.minimum(sel, med[:, None, :])
    if mode == "lowspeech":
        capped = torch.where((m.mean(dim=1) < thr)[:, None, :], capped, sel)
    a = a.clone()
    a[:, list(bins), :] = capped
    return a


def _forward_capped(model, wave, mode: str, bins, nb, thr: float):
    """model.forward with line_cap_mask applied to the total mask (polar or mag models, no noise_aware)."""
    import torch
    if model.noise_aware or model.mask_type == "crm":
        raise ValueError("line_cap supports mask_type 'polar' / 'mag' without noise_aware")
    n = wave.shape[-1]
    x = wave if n > model.n_fft else torch.nn.functional.pad(wave, (0, model.n_fft + 1 - n))
    spec = model.stft(x)
    if model.mask_type == "polar":
        m, g, phi = model.polar_masks(spec.abs())
    else:
        m, g, phi = model.mask(spec.abs()), None, None
    a = line_cap_mask(m, g, bins, nb, mode, thr)
    if phi is None:
        out = a * spec
    else:
        c, s = torch.cos(phi), torch.sin(phi)
        yr, yi = spec.real, spec.imag
        out = torch.complex(a * (c * yr - s * yi), a * (c * yi + s * yr))
    return model.istft(out, length=x.shape[-1])[..., :n]
