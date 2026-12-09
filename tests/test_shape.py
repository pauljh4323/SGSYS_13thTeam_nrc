"""nrc.shape (exp/r2-shape): fixed PESQ shaping filter.

Run: python tests/test_shape.py   (also collected by pytest if installed). No data.
The reference check needs a local copy of team 4's tune/shape2.py OUTSIDE this repo (never committed here):
  NRC_TEAM4_SHAPE2=<path to shape2.py> python tests/test_shape.py
It is skipped (and says so) when the variable is unset.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nrc import shape as S  # noqa: E402

N = 48000


def _signal(seed=0):
    rng = np.random.default_rng(seed)
    return 0.1 * rng.standard_normal(N)


def test_length_and_identity():
    y = _signal()
    for cfg in (S.TEAM4_DEFAULT, S.TEAM4_TUNED):
        assert S.shape(y, cfg).shape == y.shape
    # no high-pass, no EQ, no shelf -> identity (up to nothing: no stage runs)
    off = S.ShapeConfig(hp=0.0, cut=0.0, eq_db=None)
    assert np.array_equal(S.shape(y, off), y)
    assert S.shape(np.zeros(0), S.TEAM4_DEFAULT).size == 0


def test_passband_unity():
    # a 500 Hz tone: above the 400 Hz high-pass corner (~1 - tiny), below the 625 Hz shelf cut
    t = np.arange(N) / S.SR
    y = 0.3 * np.sin(2 * np.pi * 500.0 * t)
    out = S.shape(y, S.TEAM4_DEFAULT)
    mid = slice(4000, N - 4000)
    ratio = np.sqrt(np.mean(out[mid] ** 2) / np.mean(y[mid] ** 2))
    assert 0.85 < ratio < 1.01, ratio
    # a 3 kHz tone is attenuated by about the shelf depth (29 dB)
    y3 = 0.3 * np.sin(2 * np.pi * 3000.0 * t)
    att = 20 * np.log10(np.sqrt(np.mean(S.shape(y3, S.TEAM4_DEFAULT)[mid] ** 2) / np.mean(y3[mid] ** 2)))
    assert -30.0 < att < -28.0, att


def _team4_module():
    path = os.environ.get("NRC_TEAM4_SHAPE2")
    if not path:
        return None
    p = Path(path).resolve()
    assert ROOT not in p.parents, "the reference copy must live outside the repo"
    spec = importlib.util.spec_from_file_location("team4_shape2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_matches_team4_reference():
    ref = _team4_module()
    if ref is None:
        print("SKIP test_matches_team4_reference: NRC_TEAM4_SHAPE2 not set")
        return
    cases = [
        (S.TEAM4_DEFAULT, None),  # their DEFAULT dict
        (S.TEAM4_TUNED, dict(hp=400, hp_order=6, floor_db=-25, cut=750, depth=25, shelf_order=10,
                             eq_db=[2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0])),
        (S.ShapeConfig(hp=300.0, floor_db=-30.0, cut=1500.0, depth=10.0), dict(hp=300, floor_db=-30, cut=1500, depth=10)),
        (S.ShapeConfig(hp=0.0, cut=1000.0, depth=15.0), dict(hp=0, cut=1000, depth=15)),
    ]
    for seed in range(3):
        y = _signal(seed)
        for cfg, p in cases:
            a, b = S.shape(y, cfg), ref.shape(y, p)
            err = float(np.max(np.abs(a - b)))
            assert a.shape == b.shape and err < 1e-12, (S.config_name(cfg), seed, err)
    print(f"team 4 reference match: {len(cases)} configs x 3 random signals, max |diff| < 1e-12")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
