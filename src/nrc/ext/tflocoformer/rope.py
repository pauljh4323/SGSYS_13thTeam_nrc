"""Rotary position embedding: the subset of rotary-embedding-torch 0.9.2 (lucidrains, MIT) that TF-Locoformer uses.

RotaryEmbedding(dim) with the defaults (freqs_for='lang', theta=10000, interpolate_factor=1, no xpos) and
rotate_queries_or_keys(t) on (batch, head, seq, dim) tensors, written with plain torch ops instead of einops.
`freqs` stays an nn.Parameter (requires_grad=False) so the checkpoint keys `...pe_*.freqs` load with strict=True.
The forward-cache of the package is dropped: it stores the same values it would recompute.
Equivalence with the package is checked in scripts/gen/r2_k4_port.py (outputs identical on real inputs).
"""
from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # '... (d r) -> ... d r', r=2; stack(-x2, x1); '... d r -> ... (d r)'
    x = x.reshape(x.shape[:-1] + (-1, 2))
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = t.type(self.freqs.dtype)[..., None] * self.freqs  # einsum('..., f -> ... f')
        return freqs.repeat_interleave(2, dim=-1)  # repeat('... n -> ... (n r)', r=2)

    def rotate_queries_or_keys(self, t: torch.Tensor, seq_dim: int = -2) -> torch.Tensor:
        seq_len = t.shape[seq_dim]
        seq = torch.arange(seq_len, device=t.device, dtype=t.dtype)
        freqs = self.forward(seq)
        return apply_rotary_emb(freqs, t)


@torch.amp.autocast("cuda", enabled=False)
def apply_rotary_emb(freqs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    dtype = t.dtype
    freqs = freqs[-t.shape[-2]:]
    rot_dim = freqs.shape[-1]
    t_middle, t_right = t[..., :rot_dim], t[..., rot_dim:]
    t_transformed = (t_middle * freqs.cos() * 1.0) + (rotate_half(t_middle) * freqs.sin() * 1.0)
    return torch.cat((t[..., :0], t_transformed, t_right), dim=-1).type(dtype)
