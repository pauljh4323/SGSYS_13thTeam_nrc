"""exp/r2-combo z12 step: A1 dev table (paired delta vs z11a on gen_unseen3_dev) from eval.py per-file CSVs.
Run: python scripts/gen/r2_combo_z12_a1.py > logs/r2_combo/z12_a1_dev.txt"""
import numpy as np, pandas as pd
b = pd.read_csv('outputs/gru_v8p2z11a/eval_gen_unseen3_dev_outputs.csv').set_index('segment_id')
rows = []
for m in ('z12a', 'z12b', 'z12b_swa'):
    for w in (5, 6, 7, 8, 9):
        c = f'cmb_{m}_a1_w0{w}'
        r = pd.read_csv(f'outputs/{c}/eval_gen_unseen3_dev_pred.csv').set_index('segment_id').loc[b.index]
        d = r.pesq - b.pesq; se = d.std(ddof=1) / np.sqrt(len(d))
        rows.append(dict(cfg=c, w_z11a=w / 10, pesq=r.pesq.mean(), delta=d.mean(), se=se, z=d.mean() / se, win=(d > 0).mean()))
t = pd.DataFrame(rows)
print(f'z11a gen_unseen3_dev {b.pesq.mean():.4f}')
print(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
best = t.sort_values('delta', ascending=False).iloc[0]
print(f'BEST A1: {best.cfg} delta {best.delta:+.4f} (z {best.z:+.1f}); >= +0.01: {best.delta >= 0.01}')
