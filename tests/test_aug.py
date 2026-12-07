"""exp/r2-aug: ext_mix noise options p_syn / p_shape / p_babble (nrc.data.remix + nrc.data.synth), CPU, synthetic package.

Run: python tests/test_aug.py   (also collected by pytest if installed).
1. Options off (absent or 0) = the loader before exp/r2-aug (git 042731e), batch for batch.
2. synth_noise: every kind finite, non-silent, right length, seed-reproducible.
3. shape_eq: the applied magnitude response stays within +-12 dB and is smooth.
4. p_babble: 3-8 utterances, never of the target speaker; p_syn / p_babble / p_shape rates within tolerance.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
from nrc.data.extpool import ExtPool  # noqa: E402
from nrc.data.remix import RemixData  # noqa: E402
from nrc.data.synth import EQ_GAIN_DB, SYNTH_KINDS, eq_curve_db, shape_eq, synth_noise  # noqa: E402
from test_ext_mix import L, N, TARGET, _package  # noqa: E402

BASE_COMMIT = "042731e"


def _old_remix():
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:src/nrc/data/remix.py"], cwd=REPO, capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    path = Path(tempfile.mkdtemp()) / "remix_old.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("nrc.data.remix_old", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RemixData


def _data(cls, pool, speakers=True, **kw):
    r = np.random.default_rng(1)
    clean = (r.standard_normal((N, L)) * r.uniform(0.01, 0.2, (N, 1))).astype(np.float32)
    noise = (r.standard_normal((N, L)) * r.uniform(0.005, 0.3, (N, 1))).astype(np.float32)
    d = cls(clean, clean + noise, rms_norm_target=TARGET, ext_mix={"pool": pool, **kw}, p_speed=0.8,
            speed_range=(0.8, 1.2), p_eq=0.8, eq_gain_db=(-12, 12))
    if speakers:
        d.speakers = np.array([f"speaker{j % 4:03d}" for j in range(N)])  # 4 challenge speakers, 3 rows each
    return d


def test_off_is_identical():
    old = _old_remix()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        for kw in ({}, {"p_syn": 0.0, "p_shape": 0.0, "p_babble": 0.0}):
            a = _data(old, pool, speakers=False).batch(np.random.default_rng(7), 32)
            b = _data(RemixData, pool, **kw).batch(np.random.default_rng(7), 32)
            assert all(np.array_equal(x, y) for x, y in zip(a, b)), kw


def test_synth_kinds():
    seen = set()
    for s in range(120):
        z, kind = synth_noise(np.random.default_rng(s), L)
        z2, kind2 = synth_noise(np.random.default_rng(s), L)
        assert kind == kind2 and np.array_equal(z, z2)
        assert z.shape == (L,) and np.isfinite(z).all() and np.sqrt(np.mean(z ** 2)) > 1e-3, (kind, s)
        seen.add(kind)
    assert seen == set(SYNTH_KINDS), seen


def test_shape_eq_bounded():
    f = np.fft.rfftfreq(L, 1 / 16000)
    for s in range(50):
        g = eq_curve_db(np.random.default_rng(s), f)
        assert np.abs(g).max() <= EQ_GAIN_DB + 1e-9
        assert np.abs(np.diff(g)).max() < 1.0  # smooth: < 1 dB between adjacent 1 Hz bins
        x = np.random.default_rng(100 + s).standard_normal(L)
        y = shape_eq(np.random.default_rng(s), x)
        ratio_db = 20 * np.log10(np.abs(np.fft.rfft(y))[1:] / np.abs(np.fft.rfft(x))[1:])
        assert np.allclose(ratio_db, g[1:], atol=1e-6)  # exactly the drawn curve (zero-phase multiply)


def test_babble_speakers_and_rates():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        data = _data(RemixData, pool, p_babble=0.3, p_syn=0.3, p_shape=0.5)
        rng = np.random.default_rng(0)
        kinds, n_bab = [], 0
        for _ in range(300):
            info = {}
            c, m = data.sample(rng, info)
            assert np.isfinite(m).all() and abs(np.sqrt(np.mean(m.astype(np.float64) ** 2)) - TARGET) < 1e-5
            kinds.append(info["noise"][0])
            if info["noise"][0] == "babble" and info["noise2"] is None:
                n_bab += 1
                used = data.last_babble
                assert 3 <= len(used) <= 8, used
                assert info["target_speaker"] not in used, (info["target_speaker"], used)
            if info["noise2"] is not None:
                assert info["noise2"] != info["noise"]
        frac = {k: kinds.count(k) / len(kinds) for k in ("babble", "syn")}
        assert 0.22 <= frac["babble"] <= 0.38 and 0.22 <= frac["syn"] <= 0.38, frac
        assert n_bab > 20


def test_shape_rate():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        import nrc.data.remix as rm
        calls = []
        orig = rm.shape_eq
        rm.shape_eq = lambda rng, z: calls.append(1) or orig(rng, z)
        try:
            data = _data(RemixData, pool, p_shape=0.5, p_second=0.0)
            rng = np.random.default_rng(1)
            for _ in range(200):
                data.sample(rng)
        finally:
            rm.shape_eq = orig
        assert 70 <= len(calls) <= 130, len(calls)


def test_reproducible_and_validation():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        pool = ExtPool(_package(Path(t)), min_clean=L)
        kw = {"p_babble": 0.15, "p_syn": 0.15, "p_shape": 0.5}
        a = _data(RemixData, pool, **kw).batch(np.random.default_rng(3), 8)
        b = _data(RemixData, pool, **kw).batch(np.random.default_rng(3), 8)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        for bad in ({"p_syn": 1.5}, {"p_syn": 0.6, "p_babble": 0.6}, {"p_shape": -0.1}):
            try:
                _data(RemixData, pool, **bad)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
