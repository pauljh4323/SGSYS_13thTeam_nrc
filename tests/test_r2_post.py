"""exp/r2-post: PostFilter identity at init, params < 500 k, save/load with weights_only, level invariance."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrc.models import postfilt  # noqa: E402


def _sig(seed=0, n=48000):
    r = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    s = 0.1 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))
    return s + 0.03 * r.standard_normal(n), s


def test_identity_k1():
    torch.manual_seed(0)
    m = postfilt.PostFilter(k=1).eval()
    x, z = _sig()
    z = 0.5 * z  # z11a at its own (rms_norm) level
    y = postfilt.enhance(m, x, [z])
    assert np.max(np.abs(y - z)) < 1e-4


def test_params_and_fusion_init():
    m1, m3 = postfilt.PostFilter(k=1), postfilt.PostFilter(k=3)
    for m in (m1, m3):
        assert sum(p.numel() for p in m.parameters()) < 500_000
    x, s = _sig()
    xn, on, _ = postfilt.prepare(x, [s, s + 0.01, s - 0.01])
    with torch.no_grad():
        _, g, w, _ = m3.forward_norm(torch.tensor(xn, dtype=torch.float32)[None], torch.tensor(on, dtype=torch.float32)[None])
    assert torch.allclose(g, torch.ones_like(g))
    assert abs(float(w[0, 0].mean()) - np.exp(3) / (np.exp(3) + 2)) < 1e-5


def test_save_load_weights_only_and_level(tmp_path):
    torch.manual_seed(1)
    m = postfilt.PostFilter(k=3)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01 * torch.randn_like(p))
    m.eval()
    postfilt.save(m, tmp_path / "pf.pt", {"step": 1})
    m2 = postfilt.load(tmp_path / "pf.pt")
    x, s = _sig(2)
    c = [s, 0.7 * s, 1.3 * s]
    y1, y2 = postfilt.enhance(m, x, c), postfilt.enhance(m2, x, c)
    assert np.array_equal(y1, y2)
    y3 = postfilt.enhance(m, 0.01 * x, [0.01 * v for v in c])  # input level -40 dB: output scales with it
    assert np.max(np.abs(y3 - 0.01 * y1)) < 1e-5
