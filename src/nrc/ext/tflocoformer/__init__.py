"""TF-Locoformer DNS (MERL, Apache-2.0): inference only, the fourth candidate of the K=4 post-filter (exp/r2-k4loco).

Steps = the teammate's kit (CJY-ideas a55d483, docs/ideas/I13_k4_locoformer.md), which produced the outputs the K=4
post-filters were trained on: STFT 256 / 128 Hann on the float32 waveform (no input normalisation), the separator output
is the enhanced spectrum itself (no mask multiply), iSTFT to the input length, no 16-bit quantisation.
Weights: two plain state_dict shards (scripts/gen/convert_tfloco.py), merged and loaded with strict=True; `path` is
the list of shard files (configs list weights/tfloco_dns_1.pt and _2.pt) or a stem path weights/tfloco_dns.pt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .separator import TFLocoformerSeparator

N_FFT, HOP = 256, 128
_MODELS: dict = {}


def _shards(path) -> list[Path]:
    """[shard, shard] as given, or weights/tfloco_dns.pt -> weights/tfloco_dns_1.pt, weights/tfloco_dns_2.pt"""
    if isinstance(path, (list, tuple)):
        return [Path(p) for p in path]
    p = Path(path)
    return [p.with_name(f"{p.stem}_{i}{p.suffix}") for i in (1, 2)]


def load(path):
    key = str([str(p) for p in _shards(path)])
    if key not in _MODELS:
        model = TFLocoformerSeparator(
            num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4,
            flash_attention=False, ffn_type=["swiglu_conv1d", "swiglu_conv1d"], ffn_hidden_dim=[384, 384],
            conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)
        state: dict = {}
        for s in _shards(path):
            if not s.is_file():
                raise FileNotFoundError(f"TF-Locoformer weights not found: {s}")
            state.update(torch.load(str(s), map_location="cpu", weights_only=True))
        model.load_state_dict(state, strict=True)
        _MODELS[key] = model.eval()
    return _MODELS[key]


@torch.inference_mode()
def enhance(x: np.ndarray, path) -> np.ndarray:
    model = load(path)
    xt = torch.from_numpy(np.asarray(x, np.float32))[None]
    window = torch.hann_window(N_FFT)
    spec = torch.stft(xt, N_FFT, HOP, window=window, return_complex=True)
    out = model(spec.transpose(1, 2))[:, 0].transpose(1, 2)
    y = torch.istft(out, N_FFT, HOP, window=window, length=xt.shape[-1])
    return y[0].double().numpy()
