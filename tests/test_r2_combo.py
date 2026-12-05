"""exp/r2-combo: scripts/gen/r2_combo.py combination maths."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("r2_combo", Path(__file__).resolve().parents[1] / "scripts/gen/r2_combo.py")
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
rng = np.random.default_rng(0)
y = rng.standard_normal(48000) * 0.1
o = 0.5 * y + 0.01 * rng.standard_normal(48000)


def test_ls_match_and_a1():
    om = rc.ls_match(-3.0 * y, y)
    assert np.allclose(om, y)  # sign and level restored
    assert np.allclose(rc.combine("A1", 1.0, y, o), y)


def test_stft_roundtrip_a2_a3():
    assert np.max(np.abs(rc.combine("A2", (1.0, 1.0, 1.0), y, o) - y)) < 1e-10
    assert np.max(np.abs(rc.combine("A3", None, y, y) - y)) < 1e-10
    # A2 with equal weights = A1 with the same weight (linear, same LS-matched other)
    assert np.max(np.abs(rc.combine("A2", (0.7, 0.7, 0.7), y, o) - rc.combine("A1", 0.7, y, o))) < 1e-10


def test_grid_size():
    g = rc.grid_cfgs("mgan")
    assert sum(f == "A2" for f, _ in g.values()) == 27 and sum(f == "A1" for f, _ in g.values()) == 5
