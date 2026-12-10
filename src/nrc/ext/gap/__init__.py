"""GAP-URGENet Predictor (TF-GridNetV3, 22.09 M params), inference only (exp/r2-gap; not in main.py).

Steps = the predictive branch of GAP-URGENet's models/gap_urgenet.py at 16 kHz: predictor(x, sr=16000) on the float32
waveform (the model removes the mean, divides by the std, STFT 512 / 256 / 512 Hann, TF-GridNet, iSTFT, times the std).
nrc change: torch.istft gets length=n_samples (upstream returns 47872 of 48000 samples and zero-pads the last 128).
Weights: weights/gap_predictor_fp16.pt = plain state_dict of float16 tensors (scripts/convert_gap_weights.py); they are
cast to float32 at load, the model runs in float32. Output: ext_infer's 16-bit write (quantize=True) or the float.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Predictor.pt['cfg'] of the HF release Xiaobin-Rong/gap-urgenet @ f1916ff (= configs/cfg_train_predictor.yaml)
CONFIG = {"fft_len": 0.032, "hop_len": 0.016, "win_len": 0.032, "n_srcs": 1, "n_imics": 1, "n_layers": 10,
          "lstm_hidden_units": 200, "attn_n_head": 8, "attn_qk_output_channel": 4, "emb_dim": 96, "emb_ks": 4,
          "emb_hs": 1, "activation": "prelu", "eps": 1e-5}
_MODELS: dict = {}


def build():
    from .tfgridnet import TFGridNet
    return TFGridNet(**CONFIG)


def load_state(state: dict):
    """TFGridNet in eval mode with state (any float dtype; cast to float32), strict key match."""
    import torch
    model = build()
    model.load_state_dict({k: v.to(torch.float32) for k, v in state.items()}, strict=True)
    return model.eval()


def load(path: str | os.PathLike):
    """Model for the state_dict at path (weights/gap_predictor_fp16.pt); cached per resolved path."""
    key = str(Path(path).resolve())
    if key not in _MODELS:
        import torch
        if not Path(path).is_file():
            raise FileNotFoundError(f"GAP Predictor weights not found: {path}")
        _MODELS[key] = load_state(torch.load(str(path), map_location="cpu", weights_only=True))
    return _MODELS[key]


def run_model(model, x: np.ndarray) -> np.ndarray:
    """x: 16 kHz mono -> float64 output of the same length at the input level."""
    import torch
    with torch.inference_mode():
        xt = torch.from_numpy(np.asarray(x, np.float64).astype(np.float32)).unsqueeze(0)
        y = model(xt, sr=16000).squeeze(0).numpy().astype(np.float64)
    n = len(x)
    return y[:n] if y.size >= n else np.pad(y, (0, n - y.size))


def enhance(x: np.ndarray, weights: str | os.PathLike, quantize: bool = True) -> np.ndarray:
    """x: 16 kHz mono float64 (not all zeros) -> enhanced waveform, same length; 16-bit quantised like ext_infer."""
    y = run_model(load(weights), x)
    if not quantize:
        return y
    from ..mpsenet import quantize_like_ext_infer
    return quantize_like_ext_infer(y)
