"""exp/r2-ext CJY review: v3_test (16 synthetic noise kinds) and stress (7 types) breakdowns, information only.
Run from the repo root: python scripts/gen/r2_v3_report.py gru_v8p2z9b gru_v8p2z10a > logs/r2_v3_report.txt
Optional third argument: comma-separated sets (default v3_test,stress), e.g. v3_test for the exp/r2-aug z11a report.
Per set: overall, per kind / type (sorted by the second model's PESQ, weakest first), per SNR, dry vs reverb (v3),
paired delta second - first with SE and z. Not used for any gate."""
import sys

import numpy as np
import pandas as pd

O = 'outputs'


def load(m, s):
    d = pd.read_csv(f'{O}/{m}/eval_{s}.csv').set_index('segment_id')
    man = pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')
    for c in ('noise_category', 'noise_code', 'noise_collection'):
        d[c] = man.loc[d.index, c].values
    return d


def pd_(a, b):
    d = (b.pesq - a.loc[b.index].pesq).dropna()
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return f'{d.mean():+.3f} ± {se:.3f} (z {d.mean() / se if se and se > 0 else np.nan:+.1f})'


def table(a, b, key, ma, mb):
    rows = []
    for k, g in b.groupby(key):
        ga = a.loc[g.index]
        rows.append((k, len(g), ga.pesq.mean(), ga.snr_db.mean(), g.pesq.mean(), g.snr_db.mean(), pd_(ga, g)))
    rows.sort(key=lambda r: r[4] if key != 'target_snr_db' else r[0])
    print(f'  {"":18s} {"n":>4s}  {ma:>22s}  {mb:>22s}  delta {mb} - {ma}')
    for k, n, pa, sa, pb, sb, dd in rows:
        print(f'  {str(k):18s} {n:4d}  {pa:8.3f} / {sa:6.2f} dB  {pb:8.3f} / {sb:6.2f} dB  {dd}')


KEYS = {'v3_test': ('noise_category', 'target_snr_db', 'noise_code'), 'stress': ('noise_category', 'target_snr_db')}


def main(ma, mb, sets=('v3_test', 'stress')):
    for s in sets:
        keys = KEYS[s]
        a, b = load(ma, s), load(mb, s)
        assert a.index.sort_values().equals(b.index.sort_values()), s
        print(f'##### {s} (n {len(b)}): {ma} {a.pesq.mean():.4f} / {a.snr_db.mean():.2f} dB, '
              f'{mb} {b.pesq.mean():.4f} / {b.snr_db.mean():.2f} dB, paired {pd_(a, b)}, '
              f'fail {a.pesq.isna().sum()} / {b.pesq.isna().sum()}')
        for k in keys:
            print(f' by {k}')
            table(a, b, k, ma, mb)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *([sys.argv[3].split(',')] if len(sys.argv) > 3 else []))
