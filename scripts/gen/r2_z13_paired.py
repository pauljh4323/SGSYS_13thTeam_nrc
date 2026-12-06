"""exp/r2-z13: paired PESQ deltas of gru_v8p2z13a / gru_v8p2z13b vs the candidate gru_v8p2z11a (from r2_z12_paired.py).
Run from the repo root:
  python scripts/gen/r2_z13_paired.py gru_v8p2z13a gru_v8p2z13b > logs/r2_z13/paired.txt
Imported-idea rule (CLAUDE.md, 1251784, fixed before any z13 training): primary = pooled paired delta vs gru_v8p2z11a on
gen_unseen_test + gen_unseen2_test + gen_unseen3_test + gen_multi_test (1148 files) > 0 with z >= 2.5 for BOTH seeds;
secondary per seed = validation delta >= -0.03, val_remix delta >= -0.02, gen_low delta >= -0.03, level probe flat
(-30/-20/-10/0 dB range <= 0.02), full e2e PASS (checked separately); cumulative floor validation >= 3.60, val_remix >= 3.46.
Expected hidden effect = 0.74 x the gen_unseen3_test delta (two-point estimate, docs/leaderboard.md).
Noise groups (rule-based on noise_category; for gen_multi any component decides, impulsive > babble > stationary):
stationary/broadband, babble, impulsive, other."""
import os, sys, numpy as np, pandas as pd
O = 'outputs'; BASE = 'gru_v8p2z11a'; HIDDEN_SCALE = 0.74; MIN_Z = 2.5
PRIMARY = ['gen_unseen_test', 'gen_unseen2_test', 'gen_unseen3_test', 'gen_multi_test']
TEST = ['validation', 'val_remix'] + PRIMARY + ['gen_low']
STAT = {  # stationary / broadband (steady or slowly varying)
    'aircraft_cockpit', 'broadband_noise', 'destroyer_engine', 'destroyer_operations', 'factory', 'hf_channel',
    'military_vehicle', 'vehicle_interior', 'machine', 'wind', 'water', 'shower', 'traffic_vehicle',
    'TBUS', 'TCAR', 'TMETRO', 'rain', 'sea_waves', 'engine', 'vacuum_cleaner', 'washing_machine', 'helicopter', 'train',
    'airplane', 'crackling_fire', 'insects', 'crickets', 'pouring_water', 'toilet_flush', 'brushing_teeth', 'tooth_brushing',
    'air_conditioner', 'engine_idling', 'drilling', 'jackhammer', 'chainsaw', 'hand_saw',
    'Hiss', 'Buzz', 'Idling', 'Bus', 'Traffic_noise_and_roadway_noise', 'Stream', 'Boiling', 'Microwave_oven',
    'Subway_and_metro_and_underground', 'Water', 'Water_tap_and_faucet', 'Liquid', 'Trickle_and_dribble', 'Fill_(with_liquid)',
    'Gurgling', 'Accelerating_and_revving_and_vroom', 'Car_passing_by', 'Sawing', 'Street', 'SubwayStation',
    'street_pedestrian', 'metro_station'}
BABBLE = {'Cafe', 'CrowdedIndoor', 'Restaurant', 'airport', 'shopping_mall', 'public_square', 'Chatter', 'children_playing',
          'laughing', 'loc02', 'loc07', 'loc08', 'loc22', 'loc24', 'loc25', 'loc35', 'loc40'}
IMP = {'clock_tick', 'mouse_click', 'keyboard_typing', 'footsteps', 'clapping', 'glass_breaking', 'can_opening', 'fireworks',
       'door_wood_knock', 'water_drops', 'machine_gun', 'clap', 'click', 'door_moving', 'gun_shot', 'dog_bark', 'car_horn',
       'Gunshot_and_gunfire', 'Knock', 'Tap', 'Tick', 'Hammer', 'Thump_and_thud', 'Crack', 'Coin_(dropping)', 'Typewriter',
       'Walk_and_footsteps', 'Cupboard_open_or_close', 'Clapping', 'Cutlery_and_silverware', 'Ratchet_and_pawl', 'Camera',
       'Writing', 'Sliding_door', 'Hands', 'Run', 'Zipper_(clothing)', 'Tearing', 'Packing_tape_and_duct_tape'}

def group(cat):
    t = str(cat).split('+')
    if any(x in IMP for x in t): return 'impulsive'
    if any(x in BABBLE for x in t): return 'babble'
    if all(x in STAT for x in t): return 'stationary'
    return 'other'

def load(m, s):
    p = f'results/perfile/{BASE}/{s}.csv' if m == BASE else f'{O}/{m}/eval_{s}.csv'
    d = pd.read_csv(p).set_index('segment_id')
    if s.startswith('gen') and s != 'gen_low':
        man = pd.read_csv(f'data/gen/{s}/samples.csv').set_index('segment_id')
        d['corpus'] = man.loc[d.index, 'noise_collection'].values
        d['noise_category'] = man.loc[d.index, 'noise_category'].astype(str).values
    d['group'] = d.noise_category.map(group)
    return d

def pdelta(a, b):
    d = (a.pesq - b.loc[a.index].pesq).dropna(); se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, d.mean() / se if se > 0 else np.nan, len(d)
def fmt(t): return f'{t[0]:+.4f} ± {t[1]:.4f} (z {t[2]:+.1f}, n {t[3]})'

def test(m):
    print(f'##### {m} vs {BASE}')
    pool, res, mean, allg = [], {}, {}, []
    for s in TEST:
        r, b = load(m, s), load(BASE, s)
        assert r.index.sort_values().equals(b.index.sort_values()), s
        t = pdelta(r, b); res[s] = t; mean[s] = r.pesq.mean()
        print(f'{s:16s} {m} {r.pesq.mean():.4f}/{r.snr_db.mean():.2f} dB  base {b.pesq.mean():.4f}/'
              f'{b.snr_db.mean():.2f}  delta {fmt(t)}  fail {r.pesq.isna().sum()}')
        print('   per SNR', {k: f'{g.pesq.mean():.3f} ({fmt(pdelta(g, b))})' for k, g in r.groupby('target_snr_db')})
        print('   per group', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                               for k, g in r.groupby('group')})
        if 'corpus' in r:
            print('   per corpus', {k: f'{b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})'
                                    for k, g in r.groupby('corpus')})
        if s == 'gen_low' or s == 'validation':
            for k, g in r.groupby('noise_category'):
                print(f'     {k:24s} {b.loc[g.index].pesq.mean():.3f} -> {g.pesq.mean():.3f} ({fmt(pdelta(g, b))})')
        if s in PRIMARY:
            pool.append(r.pesq - b.loc[r.index].pesq)
            allg.append(pd.DataFrame({'d': r.pesq - b.loc[r.index].pesq, 'group': r.group}))
    ag = pd.concat(allg).dropna()
    for k, g in ag.groupby('group'):
        se = g.d.std(ddof=1) / np.sqrt(len(g))
        print(f'POOLED primary group {k:10s} {g.d.mean():+.4f} ± {se:.4f} (z {g.d.mean() / se:+.1f}, n {len(g)})')
    d = pd.concat(pool).dropna(); se = d.std(ddof=1) / np.sqrt(len(d)); z = d.mean() / se
    pm = pd.concat([load(m, s).pesq for s in PRIMARY]).mean(); pb = pd.concat([load(BASE, s).pesq for s in PRIMARY]).mean()
    print(f'POOLED primary n {len(d)} delta {d.mean():+.4f} ± {se:.4f} z {z:+.2f}  pooled mean {pm:.4f} (base {pb:.4f})')
    g3 = res['gen_unseen3_test']
    print(f'EXPECTED hidden effect (two-point estimate, {HIDDEN_SCALE} x G_unseen3_test delta): {HIDDEN_SCALE * g3[0]:+.4f}'
          f' ± {HIDDEN_SCALE * g3[1]:.4f}')
    pr = [(g, pd.read_csv(f'{O}/{m}/eval_validation_gain{g}dB.csv').pesq.mean()) for g in (-30, -20, -10, 0)]
    v = [x[1] for x in pr]; rng = max(v) - min(v)
    print('probe', [(g, round(x, 4)) for g, x in pr], 'range', round(rng, 4))
    ok = {'primary': bool(d.mean() > 0 and z >= MIN_Z), 'validation': res['validation'][0] >= -0.03,
          'val_remix': res['val_remix'][0] >= -0.02, 'gen_low': res['gen_low'][0] >= -0.03, 'probe': rng <= 0.02,
          'floor_val': mean['validation'] >= 3.60, 'floor_remix': mean['val_remix'] >= 3.46}
    print('RULE (e2e separate)', ok, 'PASS' if all(ok.values()) else 'FAIL')
    return all(ok.values()), pm

def seed_diff(a, b):
    print(f'##### seed difference {b} - {a} (paired, same files)')
    pool = []
    for s in TEST:
        ra, rb = load(a, s), load(b, s); t = pdelta(rb, ra)
        print(f'{s:16s} {fmt(t)}')
        if s in PRIMARY: pool.append(rb.pesq - ra.loc[rb.index].pesq)
    d = pd.concat(pool).dropna(); se = d.std(ddof=1) / np.sqrt(len(d))
    print(f'POOLED primary seed diff {d.mean():+.4f} ± {se:.4f} z {d.mean() / se:+.2f}')

if __name__ == '__main__':
    ms = sys.argv[1:]
    out = {m: test(m) for m in ms}
    if len(ms) == 2: seed_diff(*ms)
    print('BOTH PASS' if all(v[0] for v in out.values()) else 'NOT BOTH PASS', {m: round(v[1], 4) for m, v in out.items()})
