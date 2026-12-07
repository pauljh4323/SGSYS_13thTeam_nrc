"""exp/r2-final z12 batch: paired PESQ deltas vs the candidate gru_v8p2z11a from eval.py per-file CSVs (from r2_z11_paired.py).
Run from the repo root:
  python scripts/gen/r2_z12_paired.py test gru_v8p2z12a gru_v8p2z12b gru_v8p2z12b_swa   > logs/r2_z12/paired.txt
  python scripts/gen/r2_z12_paired.py dev <m1> <m2> ...                                  (dev scores, e.g. SWA)
  python scripts/gen/r2_z12_paired.py wise <prefix> <a1> <a2> ...                        (WiSE-FT alpha pick on dev)
Round-2 rule (CLAUDE.md revised 2026-12-05, fixed before any z12 eval): primary = pooled paired delta vs gru_v8p2z11a on
gen_unseen_test + gen_unseen2_test + gen_unseen3_test + gen_multi_test (1148 files) > 0 with z >= 2; secondary =
validation delta >= -0.03, val_remix delta >= -0.02, gen_low delta >= -0.03, level probe flat (range <= 0.02);
cumulative floor vs gru_v8p2z3e: validation >= 3.60 and val_remix >= 3.46.
Expected hidden effect = 0.74 x the gen_unseen3_test delta (two-point estimate: zw80 and MossFormerGAN, docs/leaderboard.md).
Alpha rule (fixed before any sweep): among alphas with validation delta vs z11a >= -0.02 and validation >= 3.60, the
highest mean PESQ of gen_unseen_dev, gen_unseen2_dev, gen_unseen3_dev and gen_multi_dev.
z11a per-file rows: results/perfile/gru_v8p2z11a/<split>.csv (test sets), outputs/gru_v8p2z11a/eval_<dev>_outputs.csv (dev,
16-bit outputs written by enhance.py = the same samples main.py writes)."""
import os, sys, numpy as np, pandas as pd
O = 'outputs'; BASE = 'gru_v8p2z11a'; HIDDEN_SCALE = 0.74
PRIMARY = ['gen_unseen_test', 'gen_unseen2_test', 'gen_unseen3_test', 'gen_multi_test']
TEST = ['validation', 'val_remix'] + PRIMARY + ['gen_low']
DEV = ['gen_unseen_dev', 'gen_unseen2_dev', 'gen_unseen3_dev', 'gen_multi_dev']

def load(m, s):
    if m == BASE:
        p = f'results/perfile/{BASE}/{s}.csv'
        if not os.path.exists(p): p = f'{O}/{BASE}/eval_{s}_outputs.csv'
    else:
        p = f'{O}/{m}/eval_{s}.csv'
    d = pd.read_csv(p).set_index('segment_id')
    if s.startswith('gen') and s != 'gen_low':  # corpus / scene from the set's manifest
        man = pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')
        d['corpus'] = man.loc[d.index, 'noise_collection'].values
        d['scene'] = d['corpus'] + ':' + man.loc[d.index, 'noise_category'].astype(str).values
    return d

def pdelta(a, b):
    d = (a.pesq - b.loc[a.index].pesq).dropna(); se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)
def fmt(t): return f'{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})'

def test(m):
    print(f'##### {m} vs {BASE}')
    pool, res, mean = [], {}, {}
    for s in TEST:
        r, b = load(m, s), load(BASE, s)
        assert r.index.sort_values().equals(b.index.sort_values()), s
        t = pdelta(r, b); res[s] = t; mean[s] = r.pesq.mean()
        print(f'{s:16s} {m} {r.pesq.mean():.4f}/{r.snr_db.mean():.2f} dB  base {b.pesq.mean():.4f}/'
              f'{b.snr_db.mean():.2f}  delta {fmt(t)}  fail {r.pesq.isna().sum()}')
        print('   per SNR', {k: f'{g.pesq.mean():.3f} ({fmt(pdelta(g, b))})' for k, g in r.groupby('target_snr_db')})
        if 'corpus' in r:
            print('   per corpus', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                                    for k, g in r.groupby('corpus')})
            sc = r[r.corpus.isin(['cochl', 'tau', 'wham'])]
            for k, g in sc.groupby('scene'):
                print(f'     {k:32s} {b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})')
        if s in PRIMARY: pool.append(r.pesq - b.loc[r.index].pesq)
    d = pd.concat(pool).dropna(); se = d.std(ddof=1) / np.sqrt(len(d)); z = d.mean() / se
    pm = pd.concat([load(m, s).pesq for s in PRIMARY]).mean(); pb = pd.concat([load(BASE, s).pesq for s in PRIMARY]).mean()
    print(f'POOLED primary n {len(d)} delta {d.mean():+.4f} ± {se:.4f} z {z:+.2f}  pooled mean {pm:.4f} (base {pb:.4f})')
    g3 = res['gen_unseen3_test']
    print(f'EXPECTED hidden effect (two-point estimate, {HIDDEN_SCALE} x G_unseen3_test delta): {HIDDEN_SCALE * g3[0]:+.4f}'
          f' ± {HIDDEN_SCALE * g3[1]:.4f}')
    pr = [(g, pd.read_csv(f'{O}/{m}/eval_validation_gain{g}dB.csv').pesq.mean()) for g in (-30, -20, -10, 0)]
    v = [x[1] for x in pr]; rng = max(v) - min(v)
    print('probe', [(g, round(x, 4)) for g, x in pr], 'range', round(rng, 4))
    ok = {'primary': d.mean() > 0 and z >= 2, 'validation': res['validation'][0] >= -0.03,
          'val_remix': res['val_remix'][0] >= -0.02, 'gen_low': res['gen_low'][0] >= -0.03, 'probe': rng <= 0.02,
          'floor_val': mean['validation'] >= 3.60, 'floor_remix': mean['val_remix'] >= 3.46}
    print('RULE', ok, 'PASS' if all(ok.values()) else 'FAIL')

def dev(models):
    sets = ['validation'] + DEV
    b = {s: load(BASE, s) for s in sets}
    print(f'{BASE} | ' + ' | '.join(f'{s} {b[s].pesq.mean():.4f}' for s in sets)
          + f' | sel(5) {np.mean([b[s].pesq.mean() for s in sets]):.4f}')
    out = []
    for m in models:
        r = {s: load(m, s) for s in sets}
        d = {s: pdelta(r[s], b[s]) for s in sets}
        sel = np.mean([r[s].pesq.mean() for s in sets]); devm = np.mean([r[s].pesq.mean() for s in DEV])
        dd = pd.concat([r[s].pesq - b[s].loc[r[s].index].pesq for s in DEV]).dropna()
        print(f'{m} | ' + ' | '.join(f'{r[s].pesq.mean():.4f} ({fmt(d[s])})' for s in sets)
              + f' | sel(5) {sel:.4f} | dev mean {devm:.4f} | pooled dev {dd.mean():+.4f} (z {dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))):+.1f})')
        out.append((m, d['validation'][0], r['validation'].pesq.mean(), devm))
    return out

def wise(prefix, alphas):
    rows = dev([f'{prefix}{a}' for a in alphas])
    ok = [x for x in rows if x[1] >= -0.02 and x[2] >= 3.60]
    pick = max(ok, key=lambda x: x[3]) if ok else None
    print('CHOSEN', f'{pick[0]} val delta {pick[1]:+.4f} dev mean {pick[3]:.4f}' if pick
          else 'none (no alpha with val delta >= -0.02 and val >= 3.60)')

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        for m in sys.argv[2:]: test(m)
    elif sys.argv[1] == 'dev':
        dev(sys.argv[2:])
    else:
        wise(sys.argv[2], sys.argv[3:])
