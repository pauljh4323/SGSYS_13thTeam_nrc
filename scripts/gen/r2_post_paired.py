"""exp/r2-post: paired deltas vs z11a from eval.py per-file CSVs (no scoring here).
Run from the repo root (env nrc):
  python scripts/gen/r2_post_paired.py p0                      > logs/r2_post/p0.txt
  python scripts/gen/r2_post_paired.py gate r2post_p1 r2post_p2 > logs/r2_post/gate.txt
Rule (docs/exp_r2_post.md, fixed at dbaf47f before any result): primary = gen_unseen3_test delta > 0 with z >= 2.5 AND
pooled gen_unseen_test + gen_unseen2_test + gen_unseen3_test + gen_multi_test delta > 0; secondary validation >= -0.03,
val_remix >= -0.02, gen_low >= -0.03, level probe -30/-20/-10/0 dB range <= 0.02. Expected hidden effect = 0.74 x
(cross-family) and 1.66 x (within-family) gen_unseen3_test delta.
"""
import os
import sys

import numpy as np
import pandas as pd

O, BASE = "outputs", "gru_v8p2z11a"
PRIMARY = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test"]
SETS = ["validation", "val_remix"] + PRIMARY + ["gen_low"]
SEC = {"validation": -0.03, "val_remix": -0.02, "gen_low": -0.03}
GAINS = (-30, -20, -10, 0)


def man(s):
    p = f"data/gen/{s}/samples.csv"
    return pd.read_csv(p).set_index("segment_id") if os.path.exists(p) else None


def load(m, s, gain=None):
    if m == BASE:
        p = f"results/perfile/{BASE}/{s}.csv"
        if not os.path.exists(p):
            p = f"{O}/{BASE}/eval_{s}_outputs.csv"
    else:
        p = f"{O}/{m}/eval_{s}_pred" + (f"_gain{gain:g}dB" if gain is not None else "") + ".csv"
    d = pd.read_csv(p).set_index("segment_id")
    mm = man(s)
    if mm is not None and "noise_collection" in mm:
        d["corpus"] = mm.loc[d.index, "noise_collection"].values
    return d


def diffs(m, s):
    a, b = load(m, s), load(BASE, s)
    return (a.pesq - b.loc[a.index].pesq).dropna(), a, b


def stat(d):
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, (d.mean() / se if se > 0 else np.nan), len(d)


def fmt(t):
    return f"{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})"


def p0():
    print("P0 (diagnostic only): team 10 post-filters on z11a outputs, paired PESQ delta vs z11a")
    for s in ("gen_unseen3_dev", "validation"):
        print(f"\n{s}: z11a {load(BASE, s).pesq.mean():.4f}")
        for v in ("v2", "v2aug", "v3", "all"):
            d, a, _ = diffs(f"r2post_p0_{v}", s)
            print(f"  {v:6s} PESQ {a.pesq.mean():.4f}  delta {fmt(stat(d))}  SNR {a.snr_db.mean():+.2f} dB  "
                  f"files better {100 * (d > 0).mean():.1f} %")


def gate(m):
    print(f"\n=== {m} vs {BASE} ===")
    res = {}
    for s in SETS:
        if not os.path.exists(f"{O}/{m}/eval_{s}_pred.csv"):
            print(f"  {s}: not scored")
            continue
        d, a, b = diffs(m, s)
        res[s] = d
        print(f"  {s:17s} {m} {a.pesq.mean():.4f} / {a.snr_db.mean():+.2f} dB, z11a {b.pesq.mean():.4f} / "
              f"{b.snr_db.mean():+.2f} dB, delta {fmt(stat(d))}")
    for s in ("gen_unseen3_test", "gen_unseen3_dev"):
        if s in res or os.path.exists(f"{O}/{m}/eval_{s}_pred.csv"):
            d, a, _ = diffs(m, s)
            print(f"  {s} per corpus: " + ", ".join(f"{c} {fmt(stat(d[a.loc[d.index, 'corpus'] == c]))}"
                                                     for c in sorted(a.corpus.unique())))
            print(f"  {s} per SNR: " + ", ".join(f"{t:g} dB {fmt(stat(d[a.loc[d.index, 'target_snr_db'] == t]))}"
                                                 for t in sorted(a.target_snr_db.unique())))
    ok = True
    if all(s in res for s in PRIMARY):
        pooled = stat(pd.concat([res[s] for s in PRIMARY]))
        g3 = stat(res["gen_unseen3_test"])
        prim = g3[0] > 0 and g3[2] >= 2.5 and pooled[0] > 0
        print(f"  pooled 4 sets: {fmt(pooled)}")
        print(f"  PRIMARY: G3 test {g3[0]:+.4f} z {g3[2]:+.1f} (need > 0, z >= 2.5), pooled {pooled[0]:+.4f} (need > 0)"
              f" -> {'PASS' if prim else 'FAIL'}")
        print(f"  expected hidden effect: 0.74 x {g3[0]:+.4f} = {0.74 * g3[0]:+.4f} (cross-family), "
              f"1.66 x = {1.66 * g3[0]:+.4f} (within-family)")
        ok &= prim
    else:
        print("  PRIMARY: incomplete (not all four test sets scored)")
        ok = False
    for s, thr in SEC.items():
        if s in res:
            v = res[s].mean()
            print(f"  secondary {s}: {v:+.4f} (>= {thr}) -> {'PASS' if v >= thr else 'FAIL'}")
            ok &= v >= thr
        else:
            ok = False
    pr = []
    for g in GAINS:
        p = f"{O}/{m}/eval_validation_pred_gain{g:g}dB.csv"
        if os.path.exists(p):
            pr.append((g, pd.read_csv(p).pesq.mean()))
    if len(pr) == len(GAINS):
        rng = max(v for _, v in pr) - min(v for _, v in pr)
        print("  probe: " + ", ".join(f"{g:+d} dB {v:.4f}" for g, v in pr) + f"; range {rng:.4f} (<= 0.02) -> "
              + ("PASS" if rng <= 0.02 else "FAIL"))
        ok &= rng <= 0.02
    else:
        print("  probe: incomplete")
        ok = False
    print(f"  GATE {m}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    if sys.argv[1] == "p0":
        p0()
    else:
        for m in sys.argv[2:]:
            gate(m)
