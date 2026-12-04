"""exp/r2-ideas A4: high-frequency shelf on gru_v8p2z11a outputs (inference only). Run from the repo root.

  apply <config> <split>   cached z11a outputs outputs/gru_v8p2z11a/<split>/ (scripts/enhance.py, 16-bit) -> shelf with the
                           config's hf_shelf_db / hf_shelf_hz (nrc.methods.gru_mask.apply_hf_shelf, the same function
                           main.py would run) -> outputs/<config name>/<split>/ (16-bit, same names, length checked).
                           Dev selection only (shelf on the 16-bit output, no second peak cap); score with
                           eval.py --config <config> --split <split> --from-outputs.
  dev <cfg> ...            dev table: paired PESQ delta vs z11a on gen_unseen_dev, gen_unseen2_dev, gen_unseen3_dev,
                           gen_multi_dev (outputs/<cfg>/eval_<split>_outputs.csv vs outputs/gru_v8p2z11a/eval_<split>_outputs.csv).
                           Choice rule (fixed before scoring): the highest pooled dev delta (1312 files); none if <= 0.
  test <cfg>               gate (in-memory eval.py rows, outputs/<cfg>/eval_<split>.csv) vs z11a (results/perfile/
                           gru_v8p2z11a/<split>.csv; val_remix from outputs/gru_v8p2z11a/eval_val_remix.csv):
                           primary = pooled gen_unseen_test + gen_unseen2_test + gen_unseen3_test + gen_multi_test (1148)
                           > 0 with z >= 2.5; validation >= -0.03, val_remix >= -0.02, gen_low >= -0.03; level probe
                           (validation, input gain -30/-20/-10/0 dB) range <= 0.02.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
BASE = "gru_v8p2z11a"
DEV = ["gen_unseen_dev", "gen_unseen2_dev", "gen_unseen3_dev", "gen_multi_dev"]
PRIMARY = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test"]
SECONDARY = {"validation": -0.03, "val_remix": -0.02, "gen_low": -0.03}
PROBE = [-30, -20, -10, 0]


def apply(cfg_path: str, split: str) -> None:
    from _common import load_config
    from nrc.io import read_wav, write_wav_pcm16
    from nrc.methods.gru_mask import apply_hf_shelf
    cfg = load_config(cfg_path)
    p = cfg["params"]
    src, dst = REPO / "outputs" / BASE / split, REPO / "outputs" / cfg["name"] / split
    files = sorted(src.rglob("*.wav"))
    assert files, f"no cached {BASE} outputs in {src} (run scripts/enhance.py first)"
    clipped = 0
    for f in files:
        x = read_wav(f)
        y = apply_hf_shelf(x, 16000, float(p["hf_shelf_hz"]), float(p["hf_shelf_db"]))
        assert y.shape == x.shape
        clipped += write_wav_pcm16(dst / f.relative_to(src), y)
    print(f"{cfg['name']} [{split}]: {len(files)} files, shelf {p['hf_shelf_db']} dB >= {p['hf_shelf_hz']} Hz, "
          f"clipped samples {clipped}")


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("segment_id")


def pdelta(d: pd.Series):
    d = d.dropna()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)


def fmt(t) -> str:
    return f"{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.2f}, n {t[3]})"


def paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    assert a.index.sort_values().equals(b.index.sort_values())
    return a.pesq - b.loc[a.index].pesq


def dev(cfgs) -> None:
    base = {s: load(REPO / "outputs" / BASE / f"eval_{s}_outputs.csv") for s in DEV}
    print("base " + BASE + " (16-bit outputs): " + ", ".join(f"{s} {base[s].pesq.mean():.4f}" for s in DEV))
    best = None
    for c in cfgs:
        pool, cells = [], []
        for s in DEV:
            r = load(REPO / "outputs" / c / f"eval_{s}_outputs.csv")
            d = paired(r, base[s])
            pool.append(d)
            cells.append(f"{s} {r.pesq.mean():.4f} {fmt(pdelta(d))}")
        t = pdelta(pd.concat(pool))
        print(f"{c:24s} pooled dev {fmt(t)}\n   " + "\n   ".join(cells))
        if best is None or t[0] > best[1][0]:
            best = (c, t)
    print(f"choice: {best[0]} (pooled dev {best[1][0]:+.4f})" if best[1][0] > 0 else "choice: none (no dev gain)")


def base_csv(s: str) -> Path:
    p = REPO / "results" / "perfile" / BASE / f"{s}.csv"
    return p if p.is_file() else REPO / "outputs" / BASE / f"eval_{s}.csv"


def test(c: str) -> None:
    ok, pool = True, []
    print(f"##### {c} vs {BASE}")
    for s in PRIMARY + list(SECONDARY):
        r, b = load(REPO / "outputs" / c / f"eval_{s}.csv"), load(base_csv(s))
        d = paired(r, b)
        t = pdelta(d)
        print(f"{s:17s} {r.pesq.mean():.4f} / {r.snr_db.mean():+.2f} dB  base {b.pesq.mean():.4f} / {b.snr_db.mean():+.2f} dB"
              f"  delta {fmt(t)}  fail {int(r.pesq.isna().sum())}  enhance_s {r.enhance_s.mean():.3f}")
        print("   per SNR " + ", ".join(f"{k:g}: {fmt(pdelta(g))}" for k, g in d.groupby(r.loc[d.index, "target_snr_db"])))
        if s in PRIMARY:
            pool.append(d)
        elif t[0] < SECONDARY[s]:
            ok = False
            print(f"   FAIL secondary {s}: {t[0]:+.4f} < {SECONDARY[s]}")
    t = pdelta(pd.concat(pool))
    prim = t[0] > 0 and t[2] >= 2.5
    print(f"PRIMARY pooled {'+'.join(PRIMARY)}: {fmt(t)} -> {'PASS' if prim else 'FAIL'} (> 0, z >= 2.5)")
    probe = {}
    for g in PROBE:
        p = REPO / "outputs" / c / f"eval_validation_gain{g}dB.csv"
        probe[g] = load(p).pesq.mean() if p.is_file() else np.nan
    rng = np.nanmax(list(probe.values())) - np.nanmin(list(probe.values()))
    flat = bool(np.isfinite(rng) and rng <= 0.02 and not np.isnan(list(probe.values())).any())
    print("probe " + ", ".join(f"{g} dB {v:.4f}" for g, v in probe.items()) + f"  range {rng:.4f} -> {'flat' if flat else 'NOT flat'}")
    print(f"GATE {c}: {'PASS' if prim and ok and flat else 'FAIL'}")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"apply": lambda: apply(*rest), "dev": lambda: dev(rest), "test": lambda: test(*rest)}[cmd]()
