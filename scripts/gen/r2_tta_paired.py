"""exp/r2-ext CJY review: time-shift TTA on gru_v8p2z10a (+ rms_norm) from eval.py per-file CSVs.
Run from the repo root:
  python scripts/gen/r2_tta_paired.py dev  > logs/r2_tta_dev.txt     (pick K in {2, 4})
  python scripts/gen/r2_tta_paired.py test gru_v8p2z10a_tta<K> > logs/r2_tta_paired.txt
K rule (fixed before the evals): the higher mean of the gen_unseen2_dev, gen_unseen_dev and gen_multi_dev PESQ means;
a tie (|diff| < 0.0005) picks K = 2 (cheaper).
Gate (stricter rule for an imported idea, fixed before the evals): vs gru_v8p2z10a, pooled paired delta on
gen_unseen_test + gen_unseen2_test + gen_multi_test (820) > 0 with z >= 2.5; validation delta >= -0.03,
val_remix delta >= -0.02, gen_low delta >= -0.03, level probe range <= 0.02; cumulative floor vs gru_v8p2z3e
(validation >= 3.60, val_remix >= 3.46). CPU time for 483 files is reported separately (logs/r2_tta_cpu.log)."""
import sys

import numpy as np
import pandas as pd

O = 'outputs'
BASE = 'gru_v8p2z10a'
PRIMARY = ['gen_unseen_test', 'gen_unseen2_test', 'gen_multi_test']
TEST = ['validation', 'val_remix'] + PRIMARY + ['gen_low']
DEV = ['gen_unseen2_dev', 'gen_unseen_dev', 'gen_multi_dev']
Z_MIN = 2.5


def load(m, s):
    d = pd.read_csv(f'{O}/{m}/eval_{s}.csv').set_index('segment_id')
    if s.startswith('gen') and s != 'gen_low':
        man = pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')
        d['corpus'] = man.loc[d.index, 'noise_collection'].values
    return d


def pdelta(a, b):
    d = (a.pesq - b.loc[a.index].pesq).dropna()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)


def fmt(t):
    return f'{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})'


def dev():
    means = {}
    for k in (2, 4):
        m = f'{BASE}_tta{k}'
        r = {s: load(m, s) for s in DEV}
        means[k] = np.mean([r[s].pesq.mean() for s in DEV])
        print(f'{m} | ' + ' | '.join(f'{s} {r[s].pesq.mean():.4f} / {r[s].snr_db.mean():.2f} dB' for s in DEV)
              + f' | mean {means[k]:.4f} | enhance_s {np.mean([r[s].enhance_s.mean() for s in DEV]):.3f}')
    d = {s: pdelta(load(f'{BASE}_tta4', s), load(f'{BASE}_tta2', s)) for s in DEV}
    print('tta4 - tta2 paired: ' + ' | '.join(f'{s} {fmt(t)}' for s, t in d.items()))
    k = 4 if means[4] - means[2] >= 0.0005 else 2
    print(f'CHOSEN K = {k} (mean tta2 {means[2]:.4f}, tta4 {means[4]:.4f})')


def test(m):
    print(f'##### {m} vs {BASE}')
    pool, res = [], {}
    for s in TEST:
        r, b = load(m, s), load(BASE, s)
        assert r.index.sort_values().equals(b.index.sort_values()), s
        t = pdelta(r, b)
        res[s] = t
        print(f'{s:16s} {m} {r.pesq.mean():.4f}/{r.snr_db.mean():.2f} dB  base {b.pesq.mean():.4f}/'
              f'{b.snr_db.mean():.2f}  delta {fmt(t)}  fail {r.pesq.isna().sum()}')
        print('   per SNR', {k: f'{g.pesq.mean():.3f} ({fmt(pdelta(g, b))})' for k, g in r.groupby('target_snr_db')})
        if 'corpus' in r:
            print('   per corpus', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                                    for k, g in r.groupby('corpus')})
        if s in PRIMARY:
            pool.append(r.pesq - b.loc[r.index].pesq)
        if 'enhance_s' in r:
            print(f'   enhance_s mean {r.enhance_s.mean():.3f} (base {b.enhance_s.mean():.3f})')
    d = pd.concat(pool).dropna()
    se = d.std(ddof=1) / np.sqrt(len(d))
    z = d.mean() / se
    pm = pd.concat([load(m, s).pesq for s in PRIMARY]).mean()
    pb = pd.concat([load(BASE, s).pesq for s in PRIMARY]).mean()
    print(f'POOLED primary n {len(d)} delta {d.mean():+.4f} ± {se:.4f} z {z:+.2f}  pooled mean {pm:.4f} (base {pb:.4f})')
    pr = [(g, pd.read_csv(f'{O}/{m}/eval_validation_gain{g}dB.csv').pesq.mean()) for g in (-30, -20, -10, 0)]
    v = [x[1] for x in pr]
    rng = max(v) - min(v)
    print('probe', [(g, round(x, 4)) for g, x in pr], 'range', round(rng, 4))
    ok = {'primary': d.mean() > 0 and z >= Z_MIN, 'validation': res['validation'][0] >= -0.03,
          'val_remix': res['val_remix'][0] >= -0.02, 'gen_low': res['gen_low'][0] >= -0.03, 'probe': rng <= 0.02,
          'floor_val': load(m, 'validation').pesq.mean() >= 3.60,
          'floor_remix': load(m, 'val_remix').pesq.mean() >= 3.46}
    print('RULE', ok, 'PASS' if all(ok.values()) else 'FAIL')


if __name__ == '__main__':
    if sys.argv[1] == 'dev':
        dev()
    else:
        test(sys.argv[2])
