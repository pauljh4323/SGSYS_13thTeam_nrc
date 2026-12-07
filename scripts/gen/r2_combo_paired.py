"""exp/r2-combo: C4 screen, dev pick and gate from eval.py per-file CSVs (no scoring here).
Run from the repo root (env nrc):
  python scripts/gen/r2_combo_paired.py screen mgan mpdns zip            > logs/r2_combo/screen.txt
  python scripts/gen/r2_combo_paired.py dev mgan                          > logs/r2_combo/dev_mgan.txt
  python scripts/gen/r2_combo_paired.py test cmb_mgan_a1_w07 ...           > logs/r2_combo/test.txt
Rule (CLAUDE.md "Round-2 combo rule", committed at c050fef before any combo result):
  screen: keep the top 2 models by oracle gain mean(max(z11a, model)) - mean(z11a) on gen_unseen3_dev; stop if none >= +0.05.
  dev: one config per family (A1, A2, A3, C1) = the highest gen_unseen3_dev paired delta vs z11a (validation shown only).
  gate: primary gen_unseen3_test delta > 0 with z >= 2.5 AND pooled gen_unseen_test + gen_unseen2_test + gen_unseen3_test +
  gen_multi_test delta > 0; secondary validation >= -0.03, val_remix >= -0.02, gen_low >= -0.03, probe range <= 0.02.
  Expected hidden effect = 0.74 x gen_unseen3_test delta (two-point estimate, docs/leaderboard.md)."""
import json, os, re, sys
import numpy as np, pandas as pd
O = 'outputs'; BASE = 'gru_v8p2z11a'; HIDDEN_SCALE = 0.74
MODELS = {'mgan': 'ext_mossformergan', 'mpdns': 'ext_mpsenet_dns', 'zip': 'ext_zipenhancer', 'frcrn': 'ext_frcrn'}
PRIMARY = ['gen_unseen_test', 'gen_unseen2_test', 'gen_unseen3_test', 'gen_multi_test']
TEST = ['validation', 'val_remix'] + PRIMARY + ['gen_low']
FAMILY = lambda c: re.match(r'cmb_[a-z]+_(a1|a2|a3|c1)', c).group(1).upper()


def man(s):
    return pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')


def load(m, s, gain=None):
    if m == BASE and gain is None:
        p = f'results/perfile/{BASE}/{s}.csv'
        if not os.path.exists(p): p = f'{O}/{BASE}/eval_{s}_outputs.csv'
    elif m in MODELS.values():
        p = f'{O}/{m}/eval_{s}_pred.csv'
    else:
        p = f'{O}/{m}/eval_{s}_pred' + (f'_gain{gain:g}dB' if gain is not None else '') + '.csv'
    d = pd.read_csv(p).set_index('segment_id')
    if s.startswith('gen') and s != 'gen_low':
        mm = man(s)
        d['corpus'] = mm.loc[d.index, 'noise_collection'].values
        d['scene'] = d['corpus'] + ':' + mm.loc[d.index, 'noise_category'].astype(str).values
    return d


def pdelta(a, b):
    d = (a.pesq - b.loc[a.index].pesq).dropna(); se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)


def fmt(t): return f'{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})'


def screen(models):
    print('C4 screen: model vs z11a per file (oracle = mean max(z11a, model) - mean z11a)')
    rows = []
    for k in models:
        m = MODELS[k]
        meta = {}
        for s in ('gen_unseen3_dev', 'validation'):
            mp = f'{O}/{m}/{s}_meta.json'
            if os.path.exists(mp): meta[s] = json.load(open(mp))
        for s in ('gen_unseen3_dev', 'validation'):
            r, b = load(m, s), load(BASE, s)
            b = b.loc[r.index]
            orc = np.maximum(r.pesq, b.pesq).mean() - b.pesq.mean()
            win = float((r.pesq > b.pesq).mean())
            row = dict(model=k, set=s, pesq=r.pesq.mean(), snr=r.snr_db.mean(), z11a=b.pesq.mean(),
                       corr_pesq=np.corrcoef(r.pesq, b.pesq)[0, 1], corr_delta=np.corrcoef(r.delta_pesq, b.delta_pesq)[0, 1],
                       oracle=orc, win_frac=win, cpu_s=meta.get(s, {}).get('cpu_s_per_file_mean', np.nan),
                       wall_s=meta.get(s, {}).get('wall_s_per_file_mean', np.nan), params=meta.get(s, {}).get('params'))
            rows.append(row)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    g = t[t.set == 'gen_unseen3_dev'].sort_values('oracle', ascending=False)
    keep = g[g.oracle >= 0.05].model.tolist()[:2]
    print('KEEP (top 2 by gen_unseen3_dev oracle, >= +0.05):', keep if keep else 'none -> STOP')


def dev(model):
    b3, bv = load(BASE, 'gen_unseen3_dev'), load(BASE, 'validation')
    print(f'{BASE}: gen_unseen3_dev {b3.pesq.mean():.4f}, validation {bv.pesq.mean():.4f}')
    res = []
    for c in sorted(x for x in os.listdir(O) if x.startswith(f'cmb_{model}_')):
        if not os.path.exists(f'{O}/{c}/eval_gen_unseen3_dev_pred.csv'): continue
        r = load(c, 'gen_unseen3_dev'); t = pdelta(r, b3)
        v = pdelta(load(c, 'validation'), bv) if os.path.exists(f'{O}/{c}/eval_validation_pred.csv') else (np.nan,) * 4
        res.append(dict(cfg=c, family=FAMILY(c), gu3_dev=r.pesq.mean(), d_gu3=t[0], se=t[1], z=t[2], d_val=v[0]))
    t = pd.DataFrame(res).sort_values(['family', 'd_gu3'], ascending=[True, False])
    print(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('PICK (highest gen_unseen3_dev delta per family):')
    for f, g in t.groupby('family'):
        print(f'  {f}: {g.iloc[0].cfg}  d_gu3 {g.iloc[0].d_gu3:+.4f} (z {g.iloc[0].z:+.1f})')


def test(m):
    print(f'##### {m} vs {BASE}')
    pool, res, mean = [], {}, {}
    for s in TEST:
        r, b = load(m, s), load(BASE, s)
        assert r.index.sort_values().equals(b.index.sort_values()), s
        t = pdelta(r, b); res[s] = t; mean[s] = r.pesq.mean()
        print(f'{s:16s} {r.pesq.mean():.4f}/{r.snr_db.mean():.2f} dB  base {b.pesq.mean():.4f}/'
              f'{b.snr_db.mean():.2f}  delta {fmt(t)}  fail {r.pesq.isna().sum()}')
        print('   per SNR', {k: f'{g.pesq.mean():.3f} ({fmt(pdelta(g, b))})' for k, g in r.groupby('target_snr_db')})
        if 'corpus' in r:
            print('   per corpus', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                                    for k, g in r.groupby('corpus')})
            sc = r[r.corpus.isin(['cochl', 'tau', 'wham'])]
            for k, g in sc.groupby('scene'):
                print(f'     {k:32s} {b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})')
        elif s in ('validation', 'val_remix'):
            for k, g in r.groupby('noise_category'):
                print(f'     cat {str(k):24s} {b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})')
        if s in PRIMARY: pool.append(r.pesq - b.loc[r.index].pesq)
    d = pd.concat(pool).dropna(); se = d.std(ddof=1) / np.sqrt(len(d)); z = d.mean() / se
    print(f'POOLED 4 sets n {len(d)} delta {d.mean():+.4f} ± {se:.4f} z {z:+.2f}')
    g3 = res['gen_unseen3_test']
    print(f'EXPECTED hidden effect ({HIDDEN_SCALE} x gen_unseen3_test delta): {HIDDEN_SCALE * g3[0]:+.4f} ± {HIDDEN_SCALE * g3[1]:.4f}')
    pr = []
    for gdb in (-30, -20, -10, 0):
        try: pr.append((gdb, load(m, 'validation', gdb).pesq.mean()))
        except FileNotFoundError: pass
    rng = (max(x[1] for x in pr) - min(x[1] for x in pr)) if len(pr) == 4 else np.nan
    print('probe', [(gdb, round(x, 4)) for gdb, x in pr], 'range', round(rng, 4) if rng == rng else 'not run')
    ok = {'primary_g3': g3[0] > 0 and g3[2] >= 2.5, 'primary_pooled': d.mean() > 0,
          'validation': res['validation'][0] >= -0.03, 'val_remix': res['val_remix'][0] >= -0.02,
          'gen_low': res['gen_low'][0] >= -0.03, 'probe': bool(rng <= 0.02) if rng == rng else None}
    print('RULE', ok, 'PASS' if all(v is True for v in ok.values()) else
          ('FAIL' if any(v is False for v in ok.values()) else 'INCOMPLETE'))


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    if cmd == 'screen': screen(args)
    elif cmd == 'dev': [dev(a) for a in args]
    elif cmd == 'test': [test(a) for a in args]
