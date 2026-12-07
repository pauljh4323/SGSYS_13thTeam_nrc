"""exp/r2-combo follow-up: per-file delta correlation and oracle gain of gru_v8p2z11a vs the z12 models, from existing
eval.py per-file CSVs only (no inference). Dev sets + validation only; test sets are not read.
Available per-file CSVs: validation for z12a / z12b / z12b_swa (outputs/<m>/eval_validation.csv); the 4 gen dev sets only for
z12b_swa (outputs/gru_v8p2z12b_swa/eval_<dev>.csv); z11a: results/perfile (validation), outputs/gru_v8p2z11a/eval_<dev>_outputs.csv.
corr_delta = Pearson correlation of per-file (PESQ - noisy PESQ); oracle = mean max(z11a, m) - mean z11a.
Run: python scripts/gen/r2_combo_z12_oracle.py > logs/r2_combo/z12_oracle.txt"""
import os, numpy as np, pandas as pd
B = 'gru_v8p2z11a'; MS = ['gru_v8p2z12a', 'gru_v8p2z12b', 'gru_v8p2z12b_swa']
SETS = ['gen_unseen3_dev', 'gen_unseen_dev', 'gen_unseen2_dev', 'gen_multi_dev', 'validation']

def base(s):
    p = f'results/perfile/{B}/{s}.csv' if s == 'validation' else f'outputs/{B}/eval_{s}_outputs.csv'
    return pd.read_csv(p).set_index('segment_id')

def model(m, s):
    p = f'outputs/{m}/eval_{s}_outputs.csv'  # 16-bit WAVs (z12 step, 2026-12-06); swa / validation: the older eval.py CSV
    if s == 'validation' or not os.path.exists(p) or m == 'gru_v8p2z12b_swa': p = f'outputs/{m}/eval_{s}.csv'
    return pd.read_csv(p).set_index('segment_id') if os.path.exists(p) else None

rows = []
for s in SETS:
    b = base(s); avail = {}
    for m in MS:
        r = model(m, s)
        if r is None:
            rows.append(dict(set=s, model=m.replace('gru_v8p2', ''), n=0)); continue
        r = r.loc[b.index]; avail[m] = r
        d = r.pesq - b.pesq
        rows.append(dict(set=s, model=m.replace('gru_v8p2', ''), n=len(r), z11a=b.pesq.mean(), pesq=r.pesq.mean(),
                         delta=d.mean(), corr_delta=np.corrcoef(r.delta_pesq, b.delta_pesq)[0, 1],
                         oracle=np.maximum(r.pesq, b.pesq).mean() - b.pesq.mean(), win=(d > 0).mean()))
    if len(avail) == len(MS):
        mx = np.maximum.reduce([b.pesq.values] + [r.pesq.values for r in avail.values()])
        rows.append(dict(set=s, model='z11a+all3', n=len(b), z11a=b.pesq.mean(), oracle=mx.mean() - b.pesq.mean()))
        mx = np.maximum.reduce([r.pesq.values for r in avail.values()])
        rows.append(dict(set=s, model='all3 (no z11a)', n=len(b), z11a=b.pesq.mean(), oracle=mx.mean() - b.pesq.mean()))
t = pd.DataFrame(rows)
print(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for m in MS[:2]:
    print(f'\n{m} vs z11a per corpus on gen dev sets (delta, z, n; oracle):')
    for s in SETS[:4]:
        b = base(s); mm = pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')
        r = model(m, s).loc[b.index].copy(); r['corpus'] = mm.loc[r.index, 'noise_collection'].values
        for k, g in r.groupby('corpus'):
            bb = b.loc[g.index].pesq; d = g.pesq - bb; se = d.std(ddof=1) / np.sqrt(len(d))
            print(f'  {s:16s} {str(k):12s} {d.mean():+.4f} (z {d.mean() / se:+.1f}, n {len(d)}) '
                  f'oracle {np.maximum(g.pesq, bb).mean() - bb.mean():+.4f}')
print('\nz12a vs z11a on validation per noise category (delta, z, n; oracle):')
b = base('validation'); r = model('gru_v8p2z12a', 'validation').loc[b.index]
for k, g in r.groupby('noise_category'):
    d = g.pesq - b.loc[g.index].pesq; se = d.std(ddof=1) / np.sqrt(len(d))
    o = np.maximum(g.pesq, b.loc[g.index].pesq).mean() - b.loc[g.index].pesq.mean()
    print(f'  {str(k):22s} {d.mean():+.4f} (z {d.mean() / se:+.1f}, n {len(d)}) oracle {o:+.4f}')
