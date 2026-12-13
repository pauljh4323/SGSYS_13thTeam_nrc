"""exp/r2-k4loco reduced probe (team decision 2026-12-13 evening): K4-ch96 on the first 40 validation files (rows of
validation/samples.csv, the order r2_k4_infer.py processes), mean PESQ at input -30 / -20 / -10 / 0 dB and normal level, from eval.py per-file CSVs. Pass: range <= 0.02.
Run (env nrc): python scripts/gen/r2_k4_probe40.py > logs/r2_k4loco/probe40.txt
"""
import pandas as pd

N = 40
B = "outputs/r2k4_ch96/eval_validation_pred"
P = "outputs/r2g3_p2ens/eval_validation_pred"
levels = {"-30 dB": "_gain-30dB", "-20 dB": "_gain-20dB", "-10 dB": "_gain-10dB", "0 dB": "_gain0dB", "normal": ""}
first = pd.read_csv("data/noise_reduction_challenge/validation/samples.csv", encoding="utf-8-sig").segment_id.head(N).tolist()
rows = []
for lab, suf in levels.items():
    d = pd.read_csv(B + suf + ".csv").set_index("segment_id")
    assert set(first) <= set(d.index), (lab, "missing files")
    p = pd.read_csv(P + suf + ".csv").set_index("segment_id")
    rows.append((lab, d.loc[first].pesq.mean(), int(d.loc[first].n_clipped.sum()), p.loc[first].pesq.mean()))
t = pd.DataFrame(rows, columns=["level", "ch96", "clipped", "P2-ens (ref)"])
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
rng = t.ch96.max() - t.ch96.min()
print(f"\nfirst {N} validation files; ch96 range {rng:.4f} (P2-ens {t['P2-ens (ref)'].max() - t['P2-ens (ref)'].min():.4f})")
print("PROBE", "PASS" if rng <= 0.02 and t.clipped.sum() == 0 else "FAIL")
