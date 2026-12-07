"""exp/r2-ext seventh batch: paired PESQ deltas vs the candidate gru_v8p2z7w from eval.py per-file CSVs.
Run from the repo root:
  python scripts/gen/r2_z8_paired.py test gru_v8p2z8w gru_v8p2z8c      > logs/r2_z8_paired.txt
  python scripts/gen/r2_z8_paired.py dev <prefix> <a1> <a2> ...        (WiSE-FT alpha sweep on dev; fixed rule below)
Round-2 rule (CLAUDE.md): primary = pooled paired delta on gen_unseen_test + gen_multi_test + gen_low > 0 with z >= 2;
secondary = validation delta >= -0.03, val_remix delta >= -0.02, level probe flat (range <= 0.02);
cumulative floor vs gru_v8p2z3e: validation >= 3.60 and val_remix >= 3.46.
Alpha rule (fixed before the sweep): among alphas with validation delta vs z7w >= -0.02 and validation >= 3.60, the highest mean of
gen_unseen_dev and gen_multi_dev PESQ."""
import sys, numpy as np, pandas as pd
O = 'outputs'; BASE = 'gru_v8p2z7w'
TEST = ['validation', 'val_remix', 'gen_unseen_test', 'gen_multi_test', 'gen_low']
def corpus(cat):
    def one(c): return 'DEMAND' if c.startswith('T') and c.isupper() else ('MUSAN' if c in ('free-sound', 'sound-bible') else 'ESC-50')
    return '+'.join(sorted({one(c) for c in str(cat).split('+')}, key=['DEMAND', 'ESC-50', 'MUSAN'].index)) if '+' in str(cat) else one(str(cat))
def load(m, s): return pd.read_csv(f'{O}/{m}/eval_{s}.csv').set_index('segment_id')
def pdelta(a, b):
    d = (a.pesq - b.loc[a.index].pesq).dropna(); se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)
def fmt(t): return f'{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})'

def test(m):
    print(f'##### {m} vs {BASE}')
    pool, res = [], {}
    for s in TEST:
        r, b = load(m, s), load(BASE, s)
        t = pdelta(r, b); res[s] = t
        print(f'{s:16s} {m} {r.pesq.mean():.4f}/{r.snr_db.mean():.2f} dB  base {b.loc[r.index].pesq.mean():.4f}/'
              f'{b.loc[r.index].snr_db.mean():.2f}  delta {fmt(t)}  fail {r.pesq.isna().sum()}')
        print('   per SNR', {k: f'{g.pesq.mean():.3f} ({fmt(pdelta(g, b))})' for k, g in r.groupby('target_snr_db')})
        if s.startswith('gen'):
            if s != 'gen_low':
                print('   per corpus', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                                        for k, g in r.groupby(r.noise_category.map(corpus))})
            pool.append(r.pesq - b.loc[r.index].pesq)
        if 'enhance_s' in r: print(f'   enhance_s mean {r.enhance_s.mean():.3f}')
    d = pd.concat(pool).dropna(); se = d.std(ddof=1) / np.sqrt(len(d)); z = d.mean() / se
    print(f'POOLED gen n {len(d)} delta {d.mean():+.4f} ± {se:.4f} z {z:+.2f}  pooled mean '
          f'{np.mean([load(m, s).pesq.mean() for s in TEST[2:]]):.4f} (set-mean) / '
          f'{pd.concat([load(m, s).pesq for s in TEST[2:]]).mean():.4f} (file-mean)')
    pr = [(g, pd.read_csv(f'{O}/{m}/eval_validation_gain{g}dB.csv').pesq.mean()) for g in (-30, -20, -10, 0)]
    v = [x[1] for x in pr]; rng = max(v) - min(v)
    print('probe', [(g, round(x, 4)) for g, x in pr], 'range', round(rng, 4))
    ok = {'primary': d.mean() > 0 and z >= 2, 'validation': res['validation'][0] >= -0.03,
          'val_remix': res['val_remix'][0] >= -0.02, 'probe': rng <= 0.02,
          'floor_val': load(m, 'validation').pesq.mean() >= 3.60, 'floor_remix': load(m, 'val_remix').pesq.mean() >= 3.46}
    print('RULE', ok, 'PASS' if all(ok.values()) else 'FAIL')

def dev(prefix, alphas):
    sets = ['validation', 'gen_unseen_dev', 'gen_multi_dev']
    b = {s: load(BASE, s) for s in sets}
    print(f'base {BASE} | ' + ' | '.join(f'{b[s].pesq.mean():.4f}' for s in sets))
    rows = []
    for a in alphas:
        m = f'{prefix}{a}'; r = {s: load(m, s) for s in sets}
        d = {s: pdelta(r[s], b[s]) for s in sets}
        devm = (r['gen_unseen_dev'].pesq.mean() + r['gen_multi_dev'].pesq.mean()) / 2
        q = d['validation'][0] >= -0.02 and r['validation'].pesq.mean() >= 3.60; rows.append((a, d['validation'][0], devm, q))
        print(f'{m} | ' + ' | '.join(f'{r[s].pesq.mean():.4f} ({fmt(d[s])})' for s in sets) + f' | dev mean {devm:.4f} | {"yes" if q else "no"}')
    ok = [x for x in rows if x[3]]
    pick = max(ok, key=lambda x: x[2]) if ok else None
    print('CHOSEN', f'{prefix}{pick[0]} val delta {pick[1]:+.4f} dev mean {pick[2]:.4f}' if pick else 'none (no alpha with val delta >= -0.02 and val >= 3.60)')

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        for m in sys.argv[2:]: test(m)
    else:
        dev(sys.argv[2], sys.argv[3:])
