"""exp/r2-final: SGDR learning rate, SWA averaging and their config checks in scripts/train_dpesq.py (CPU, no data).

Run: python tests/test_r2_final.py   (also collected by pytest if installed).
- sgdr_lr: lr_max at the first step of every cycle, lr_min at the last, strictly decreasing inside a cycle, periodic.
- parse_schedule: the gru_v8p2z12b config gives snapshot epochs 90 / 120 / 150 / 180; invalid combinations raise.
- stream_shard_writer: the package builder's streamed shard writer equals ShardWriter byte for byte.
- swa_update / swa_state on a real GRUMask (gru_v8p2z12b model config): averaging N identical snapshots is exactly the
  identity; two different snapshots give their mean; a changed buffer raises; the saved SWA weights load with
  torch.load(weights_only=True).
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]

import torch  # noqa: E402
import yaml  # noqa: E402
from train_dpesq import parse_schedule, sgdr_lr, swa_state, swa_update  # noqa: E402

from nrc.models.gru_mask import GRUMask, save_weights  # noqa: E402

CFG = yaml.safe_load((REPO / "configs" / "dl" / "gru_v8p2z12b.yaml").read_text(encoding="utf-8"))


def test_sgdr_lr():
    T, hi, lo = 2430, 5e-5, 1e-6
    lrs = [sgdr_lr(s, T, hi, lo) for s in range(3 * T)]
    for c in range(3):
        assert lrs[c * T] == hi and math.isclose(lrs[c * T + T - 1], lo, rel_tol=0, abs_tol=1e-18)
        cyc = lrs[c * T:(c + 1) * T]
        assert all(a > b for a, b in zip(cyc, cyc[1:]))
    assert lrs[:T] == lrs[T:2 * T] == lrs[2 * T:]
    assert math.isclose(sgdr_lr(1215, 2431, hi, lo), (hi + lo) / 2, rel_tol=1e-12)  # midpoint of an odd cycle


def test_parse_schedule():
    t = CFG["train"]
    sched, swa = parse_schedule(t, int(t["epochs"]), None, None, "group")
    assert sched == {"type": "sgdr", "cycle_epochs": 30, "lr_max": 5e-5, "lr_min": 1e-6}
    assert swa["epochs"] == [90, 120, 150, 180] and swa["last_cycles"] == 4
    assert parse_schedule({}, 300, 20, None, "group") == (None, None)
    bad = [
        (dict(t, swa={"last_cycles": 4}, lr_schedule=None), 180, None, None, "group"),  # swa without sgdr
        (t, 170, None, None, "group"),                                                # epochs not a multiple
        (dict(t, swa={"last_cycles": 7}), 180, None, None, "group"),                  # more cycles than exist
        (t, 180, 20, None, "group"),                                                  # early stop on
        (t, 180, None, 0.999, "group"),                                               # EMA on
        (t, 180, None, None, "batch"),                                                # BatchNorm
        (dict(t, lr_schedule={"type": "step", "cycle_epochs": 30, "lr_max": 1, "lr_min": 0}), 180, None, None,
         "group"),
    ]
    for args in bad:
        try:
            parse_schedule(*args)
        except ValueError:
            continue
        raise AssertionError(f"parse_schedule accepted {args[1:]}")


def _model(seed: int) -> GRUMask:
    torch.manual_seed(seed)
    m = GRUMask(**CFG["model"])
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.01)  # the zero-init heads become non-trivial
    return m


def test_swa_identity_and_mean():
    m = _model(0)
    keys = {k for k, _ in m.named_parameters()}
    sd = m.state_dict()
    acc = None
    for _ in range(4):
        acc = swa_update(acc, sd, keys)
    avg = swa_state(acc, sd)
    assert acc["n"] == 4 and set(avg) == set(sd)
    assert all(torch.equal(avg[k], sd[k]) for k in sd), "SWA of identical weights must be the identity"
    m2 = _model(1)
    sd2 = m2.state_dict()
    acc = swa_update(swa_update(None, sd, keys), sd2, keys)
    avg = swa_state(acc, sd)
    for k in keys:
        assert torch.allclose(avg[k], (sd[k] + sd2[k]) / 2, atol=1e-7), k
    for k in set(sd) - keys:  # buffers: copied (equal in both)
        assert torch.equal(avg[k], sd[k]), k
    sd3 = {k: v.clone() for k, v in sd.items()}
    buf = next(k for k in sd3 if k not in keys and sd3[k].is_floating_point())
    sd3[buf] += 1.0
    try:
        swa_update(swa_update(None, sd, keys), sd3, keys)
    except ValueError:
        pass
    else:
        raise AssertionError("a changed buffer must raise")


def test_swa_checkpoint_weights_only():
    m = _model(2)
    keys = {k for k, _ in m.named_parameters()}
    acc = swa_update(swa_update(None, m.state_dict(), keys), _model(3).state_dict(), keys)
    m.load_state_dict(swa_state(acc, m.state_dict()))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "swa.pt"
        save_weights(p, m, epoch=180, pesq=float("nan"), config="gru_v8p2z12b", swa_n=acc["n"], swa_epochs="90,120")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        m2 = GRUMask(**ck["model_cfg"])
        m2.load_state_dict(ck["model_state"])
        assert ck["swa_n"] == 2 and all(torch.equal(a, b) for a, b in zip(m.state_dict().values(),
                                                                          m2.state_dict().values()))


def test_stream_shard_writer():
    """build_ext_package.StreamShardWriter = ShardWriter byte for byte (shards + index.csv); RowReader = ShardStore;
    abort leaves no .part file; free_memory_gb is positive."""
    import numpy as np
    sys.path.insert(0, str(REPO / "scripts" / "gen"))
    from build_ext_package import RowReader, StreamShardWriter, free_memory_gb

    from nrc.data.extpool import ShardStore, ShardWriter
    rng = np.random.default_rng(0)
    arrs = [rng.integers(-32768, 32767, size=int(n), dtype=np.int16) for n in rng.integers(1, 900, size=40)]
    arrs.append(rng.integers(-5, 5, size=2500, dtype=np.int16))  # longer than a shard: gets a shard of its own
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a", Path(d) / "b"
        wa, wb = ShardWriter(a, ["k"], shard_samples=2000), StreamShardWriter(b, ["k"], shard_samples=2000)
        for i, x in enumerate(arrs):
            wa.add(x, k=i)
            wb.add(x, k=i)
        assert wa.close() == wb.close()
        fa, fb = sorted(p.name for p in a.iterdir()), sorted(p.name for p in b.iterdir())
        assert fa == fb and len(fa) > 3, (fa, fb)
        for n in fa:
            assert (a / n).read_bytes() == (b / n).read_bytes(), n
        st, rr = ShardStore(b), RowReader(b)
        for k, x in enumerate(arrs):
            assert np.array_equal(st.get(k), x) and np.array_equal(rr.get(k), x)
        rr.close()
        del st  # release the memory maps (Windows cannot delete mapped files)
        c = Path(d) / "c"
        wc = StreamShardWriter(c, ["k"], shard_samples=2000)
        wc.add(arrs[0], k=0)
        wc.abort()
        assert not list(c.iterdir())
    assert free_memory_gb() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
    print("all r2-final tests passed")
