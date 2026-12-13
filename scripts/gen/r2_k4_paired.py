"""exp/r2-k4loco: K4-ch96 / K4-ch64 vs P2-ens, paired per file from eval.py per-file CSVs (no scoring here).
Rule (docs/experiments/r2_k4loco.md, committed before results):
  primary   gen_unseen3_test delta > 0 with z >= 2.5
  secondary validation delta >= -0.03; probe: range of mean validation PESQ at input -30/-20/-10/0 dB <= 0.02;
            no clipping (eval.py clipped column == 0 on every gated set)
  choice    ch96 if both pass and ch96 G3 delta >= ch64 G3 delta; else ch64 if it passes; else none (P2-ens stays)
  report    gen_multi_test, val_remix, control p2ens_pk (P2-ens + peak 0.9) where present
P2-ens = outputs/r2g3_p2ens/eval_<set>_pred[_gain<g>dB].csv (exp/r2-gate3).
Run (env nrc): python scripts/gen/r2_k4_paired.py > logs/r2_k4loco/gate.txt
"""
import os

import numpy as np
import pandas as pd

BASE = "r2g3_p2ens"
CANDS = {"ch96": "r2k4_ch96", "ch64": "r2k4_ch64"}
CONTROL = {"p2ens_pk": "r2k4_p2ens_pk"}
GATED = ["gen_unseen3_test", "validation"]
REPORT = ["gen_multi_test", "val_remix"]
GAINS = (-30, -20, -10, 0)


def path(m, s, g=None):
    return f"outputs/{m}/eval_{s}_pred" + (f"_gain{g:g}dB" if g is not None else "") + ".csv"


def load(m, s, g=None):
    return pd.read_csv(path(m, s, g)).set_index("segment_id")


def stat(d):
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)


def pair(m, s):
    a, b = load(m, s), load(BASE, s)
    assert set(a.index) == set(b.index), f"{m} {s}: file sets differ"
    assert a.pesq.notna().all() and b.pesq.notna().all(), f"{m} {s}: PESQ failures"
    return (a.pesq - b.pesq.reindex(a.index)), a


def clipped(a):
    return int(a["n_clipped"].fillna(0).sum())


def main():
    res, verdict = {}, {}
    print("set | n | P2-ens | " + " | ".join(f"{c} mean, delta (z)" for c in list(CANDS) + list(CONTROL)))
    for s in GATED + REPORT:
        if not os.path.isfile(path(BASE, s)):
            continue
        cells = []
        for c, m in {**CANDS, **CONTROL}.items():
            if os.path.isfile(path(m, s)):
                d, a = pair(m, s)
                mu, se, z, n = stat(d)
                res[(c, s)] = (a.pesq.mean(), mu, z, n, clipped(a))
                cells.append(f"{a.pesq.mean():.4f}, {mu:+.4f} ({z:.1f})")
            else:
                cells.append("n/a")
        print(f"{s}{'' if s in GATED else ' (report)'} | {len(load(BASE, s))} | {load(BASE, s).pesq.mean():.4f} | "
              + " | ".join(cells))
    probe = {}
    for c, m in CANDS.items():
        if all(os.path.isfile(path(m, "validation", g)) for g in GAINS):
            v = [load(m, "validation", g).pesq.mean() for g in GAINS]
            probe[c] = (v, max(v) - min(v), sum(clipped(load(m, "validation", g)) for g in GAINS))
    vb = [load(BASE, "validation", g).pesq.mean() for g in GAINS]
    print(f"probe -30/-20/-10/0 dB | P2-ens " + "/".join(f"{x:.4f}" for x in vb) + f" (range {max(vb) - min(vb):.4f}) | "
          + " | ".join(f"{c} " + "/".join(f"{x:.4f}" for x in probe[c][0]) + f" (range {probe[c][1]:.4f})"
                       for c in probe))
    for c in CANDS:
        print(f"\n=== {c} vs P2-ens ===")
        if (c, "gen_unseen3_test") not in res or (c, "validation") not in res or c not in probe:
            print("  INCOMPLETE")
            verdict[c] = None
            continue
        _, g3, z3, _, cl3 = res[(c, "gen_unseen3_test")]
        _, dv, _, _, clv = res[(c, "validation")]
        checks = {"primary G_unseen3_test delta > 0, z >= 2.5": g3 > 0 and z3 >= 2.5,
                  "validation delta >= -0.03": dv >= -0.03,
                  "probe range <= 0.02": probe[c][1] <= 0.02,
                  "no clipping (gated sets + probe)": cl3 == 0 and clv == 0 and probe[c][2] == 0}
        for k, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {k}")
        verdict[c] = all(checks.values())
        print(f"  -> {'PASS' if verdict[c] else 'FAIL'}")
    print()
    if None in verdict.values():
        print("CHOICE: incomplete")
    elif verdict["ch96"] and verdict["ch64"]:
        pick = "ch96" if res[("ch96", "gen_unseen3_test")][1] >= res[("ch64", "gen_unseen3_test")][1] else "ch64"
        print(f"CHOICE: {pick}")
    elif verdict["ch64"]:
        print("CHOICE: ch64")
    elif verdict["ch96"]:
        print("CHOICE: none (ch96 passes, ch64 fails: the rule text picks ch96 only when both pass -> ambiguous -> P2-ens)")
    else:
        print("CHOICE: none (P2-ens stays final)")


if __name__ == "__main__":
    main()
