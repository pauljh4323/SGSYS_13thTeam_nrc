"""exp/r2-gate3: P2-ens / P3a / P3b vs P2, paired per file from eval.py per-file CSVs (no scoring here).
Rules as committed on exp/r2-p3 (docs/experiments/r2_p3.md; P3 bbb34d6, P2-ens fb938ce), identical for all three:
  primary   gen_unseen3_test delta > 0 with z >= 2.5 AND pooled gen_unseen_test + gen_unseen2_test + gen_unseen3_test +
            gen_multi_test (1148 files) delta > 0
  secondary validation delta >= -0.03, val_remix >= -0.02, gen_low >= -0.03
  probe     validation input -30/-20/-10/0 dB: range of mean PESQ <= 0.02
  P3 choice: among passing P3 variants, the higher local gen_unseen3_dev. Expected hidden effect = 1.17 x G3-test delta.
P2 = outputs/r2post_p2/eval_<set>_pred[_gain<g>dB].csv (exp/r2-post gate, r2-ready 5ba0ca1 post-filter).
Run (env nrc): python scripts/gen/r2_gate3_paired.py > logs/r2_gate3/gate.txt
"""
import os

import numpy as np
import pandas as pd

BASE = "r2post_p2"
CANDS = {"p2ens": "r2g3_p2ens", "p3a": "r2g3_p3a", "p3b": "r2g3_p3b"}
PRIMARY = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test"]
SETS = ["gen_unseen3_test", "gen_unseen_test", "gen_unseen2_test", "gen_multi_test", "gen_low", "validation",
        "val_remix", "gen_unseen3_dev"]
SEC = {"validation": -0.03, "val_remix": -0.02, "gen_low": -0.03}
GAINS = (-30, -20, -10, 0)
LABEL = {"gen_unseen3_test": "G_unseen3_test", "gen_unseen_test": "G_unseen_test", "gen_unseen2_test": "G_unseen2_test",
         "gen_multi_test": "G_multi_test", "gen_low": "G_low", "validation": "validation", "val_remix": "val_remix",
         "gen_unseen3_dev": "G_unseen3_dev (P3 choice, not gated)"}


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
    b = b.loc[a.index]
    return a.pesq - b.pesq, a.snr_db - b.snr_db, a, b


def main():
    res, rows = {c: {} for c in CANDS}, []
    for s in SETS:
        if not os.path.exists(path(BASE, s)):
            continue
        b = load(BASE, s)
        row = [LABEL[s], f"{len(b)}", f"{b.pesq.mean():.4f} / {b.snr_db.mean():+.2f}"]
        for c, m in CANDS.items():
            if not os.path.exists(path(m, s)):
                row += ["n/a"] * 3
                continue
            d, ds, a, _ = pair(m, s)
            res[c][s] = d
            t = stat(d)
            row += [f"{a.pesq.mean():.4f}", f"{t[0]:+.4f} ({t[2]:+.1f})", f"{ds.mean():+.2f}"]
        rows.append(row)
    pooled = {c: stat(pd.concat([res[c][s] for s in PRIMARY])) for c in CANDS if all(s in res[c] for s in PRIMARY)}
    rows.append(["pooled 4 test sets", "1148", ""] + sum(
        ([" ", f"{pooled[c][0]:+.4f} ({pooled[c][2]:+.1f})", " "] if c in pooled else ["n/a"] * 3 for c in CANDS), []))
    probe = {}
    for c, m in list(CANDS.items()) + [("p2", BASE)]:
        if all(os.path.exists(path(m, "validation", g)) for g in GAINS):
            v = [load(m, "validation", g).pesq.mean() for g in GAINS]
            probe[c] = (v, max(v) - min(v))
    rows.append(["probe range -30/-20/-10/0", "164x4", f"{probe['p2'][1]:.4f}" if "p2" in probe else "n/a"] + sum(
        ([f"{probe[c][1]:.4f}", " ", " "] if c in probe else ["n/a"] * 3 for c in CANDS), []))
    hdr = ["set", "n", "P2 PESQ / SNR dB"] + sum(([f"{c} PESQ", f"{c} dPESQ (z)", f"{c} dSNR"] for c in CANDS), [])
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(r) + " |")

    verdict = {}
    for c in CANDS:
        print(f"\n=== {c} vs P2 ===")
        ok = True
        if c in pooled:
            g3 = stat(res[c]["gen_unseen3_test"])
            p1 = g3[0] > 0 and g3[2] >= 2.5
            p2 = pooled[c][0] > 0
            print(f"  primary G3 test {g3[0]:+.4f} z {g3[2]:+.2f} (> 0, z >= 2.5): {'PASS' if p1 else 'FAIL'}")
            print(f"  primary pooled 4 sets {pooled[c][0]:+.4f} z {pooled[c][2]:+.2f} (> 0): {'PASS' if p2 else 'FAIL'}")
            print(f"  expected hidden effect 1.17 x {g3[0]:+.4f} = {1.17 * g3[0]:+.4f}")
            ok &= p1 and p2
        else:
            print("  primary: incomplete")
            ok = False
        for s, thr in SEC.items():
            if s in res[c]:
                v = res[c][s].mean()
                print(f"  secondary {s} {v:+.4f} (>= {thr}): {'PASS' if v >= thr else 'FAIL'}")
                ok &= v >= thr
            else:
                print(f"  secondary {s}: incomplete")
                ok = False
        if c in probe:
            v, rng = probe[c]
            print("  probe " + ", ".join(f"{g:+d} dB {x:.4f}" for g, x in zip(GAINS, v))
                  + f"; range {rng:.4f} (<= 0.02): {'PASS' if rng <= 0.02 else 'FAIL'}")
            ok &= rng <= 0.02
        else:
            print("  probe: incomplete")
            ok = False
        for s in ("gen_unseen3_test",):
            if s in res[c]:
                a = load(CANDS[c], s)
                d = res[c][s]
                print("  G3 test per SNR: " + ", ".join(
                    f"{t:g} dB {d[a.target_snr_db == t].mean():+.4f}" for t in sorted(a.target_snr_db.unique())))
                print("  G3 test per category: " + ", ".join(
                    f"{k} {d[a.noise_category == k].mean():+.3f}" for k in sorted(a.noise_category.unique())))
        if "gen_unseen3_dev" in res[c]:
            print(f"  local G_unseen3_dev {load(CANDS[c], 'gen_unseen3_dev').pesq.mean():.4f}")
        verdict[c] = ok
        print(f"  GATE {c}: {'PASS' if ok else 'FAIL'}")
    p3 = [c for c in ("p3a", "p3b") if verdict.get(c)]
    if p3:
        best = max(p3, key=lambda c: load(CANDS[c], "gen_unseen3_dev").pesq.mean()
                   if os.path.exists(path(CANDS[c], "gen_unseen3_dev")) else -np.inf)
        print(f"\nP3 candidate (higher local G_unseen3_dev among passing): {best}")
    else:
        print("\nP3 candidate: none passes")


if __name__ == "__main__":
    main()
