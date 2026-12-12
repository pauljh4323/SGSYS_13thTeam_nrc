# Leaderboard log

Living log of the course leaderboard. Update by adding a new snapshot at the top of "Snapshots" (newest first) and
refreshing "Our status". Standings live only in this file; do not copy them elsewhere.

Sheet (updated continuously by the TA):
https://docs.google.com/spreadsheets/d/1Jebd63s24CKjO6MOe14fef9j_coWdc87011rAgsibtI/edit?gid=1596638433

## Rounds and deadlines

| round | scope | dates | ranking rule |
|---|---|---|---|
| 1 | Traditional DSP only (no ML/DL in the submitted algorithm) | ends 2026-11-17 23:59 KST | at least one submission needed to be ranked |
| 2 | Deep learning | 2026-11-18 to 2026-12-13 KST | mean PESQ-WB on the hidden test (see docs/round2_plan.md) |

Metric: PESQ-WB (pesq==0.0.4, 16 kHz) on the hidden test set.

Hidden test (per the sheet, round 2): 483 files whose noise sources do not overlap train/validation; the TA may
replace the set if its noise diversity turns out to be low.

## Our status (as of 2026-12-12; rank rows as of 2026-12-07 15:00 KST)

| item | value |
|---|---|
| round-1 final | sub-20261116 = dsp-v7 (dsp_k), hidden PESQ 2.0334, rank 12 |
| round-2 board entry | sub-20261209 = P2 (gru_v8p2z11a + MP-SENet DNS + ZipEnhancer -> PESQ fusion post-filter), hidden PESQ 3.6179 (score reported by the team on 2026-12-12; no board snapshot recorded, rank not recorded) |
| previous entry | sub-20261203 = gru_v8p2z11a + rms_norm, hidden PESQ 3.2910 (1st of 15 ranked teams on 2026-12-07 15:00 KST; +0.0945 over #2 2조 3.1965) |
| entry before | sub-20261129 = gru_v8p2zw80 + rms_norm, hidden PESQ 3.0931 (2nd of 11 on 2026-12-01) |

Hidden-score predictor: the hidden noise is all unseen, and G_unseen_test is the closest of our held-out sets to the
hidden score (see "Calibration").

## Snapshots

### 2026-12-07 15:00 KST

Round 2

| rank | team | PESQ |
|---|---|---|
| 1 | 13조 (us; sub-20261203 = gru_v8p2z11a + rms_norm; 2 submissions) | 3.2910 |
| 2 | 2조 | 3.1965 |
| 3 | 7조 | 3.1501 |
| 4 | 16조 | 3.0643 |
| 5 | 12조 | 3.0530 |
| 6 | 8조 | 2.9132 |
| 7 | 10조 | 2.9092 |
| 8 | 1조 (new) | 2.8414 |
| 9 | 14조 | 2.8208 |
| 10 | 6조 | 2.8190 |
| 11 | 3조 | 2.7689 |
| 11 | 5조 | 2.7689 |
| 13 | 4조 | 2.3521 |
| 14 | 15조 | 2.0018 |
| 15 | 9조 | 1.7141 |
| - | 11조 | no submission |

### 2026-12-07 14:37 KST

Round 2. Only our own row and rank were recorded.

| rank | team | PESQ |
|---|---|---|
| 1 | 13조 (us; sub-20261203 = gru_v8p2z11a + rms_norm) | 3.2910 |

### 2026-12-01 23:27 KST

Round 2

| rank | team | PESQ |
|---|---|---|
| 1 | 7조 | 3.1501 |
| 2 | 13조 (us; sub-20261129 = gru_v8p2zw80 + rms_norm) | 3.0931 |
| 3 | 16조 | 3.0643 |
| 4 | 10조 | 2.9092 |
| 5 | 6조 | 2.8190 |
| 6 | 3조 | 2.7689 |
| 6 | 5조 | 2.7689 |
| 8 | 4조 | 2.3521 |
| 9 | 15조 | 2.0018 |
| 10 | 12조 | 1.9169 |
| 11 | 9조 | 1.7141 |

Sheet note: the hidden set is 483 files whose noise sources do not overlap train/validation, and may be replaced if
noise diversity is low.

### Round 1 final (round 1 closed 2026-11-17; recorded 2026-12-04)

Only our own row was recorded.

| rank | team | PESQ |
|---|---|---|
| 12 | 13조 (us; sub-20261116 = dsp-v7 = dsp_k) | 2.0334 |

### 2026-11-11 16:02 KST

Round 1

| rank | team | submissions | PESQ |
|---|---|---|---|
| 1 | 4조 | 1 | 2.0975 |
| 2 | 6조 | 1 | 1.8823 |
| 3 | 10조 | 1 | 1.8018 |
| 4 | 5조 | 1 | 1.6553 |
| - | TA baseline (Wiener) | - | 1.5980 |
| - | 13조 (us) | 0 | not submitted |

Round 2: board empty.

## Calibration

TA Wiener baseline on the leaderboard: 1.5980. Our reproduction of the same Wiener baseline on validation: 1.5987
(16-bit outputs; results/experiments.csv). Difference -0.0007, so validation and hidden test look comparable for the
baseline; this is one point and need not hold for stronger methods.

Our own submissions (fill in after each confirmed submission):

| version | date | val PESQ | leaderboard PESQ | difference (LB - val) |
|---|---|---|---|---|
| sub-20261116 = dsp_k (dsp-v7, round 1) | 2026-11-16 | 1.9884 | 2.0334 | +0.0450 |
| sub-20261129 = gru_v8p2zw80 + rms_norm | 2026-11-29 | 3.6393 | 3.0931 | -0.5462 |
| sub-20261203 = gru_v8p2z11a + rms_norm | 2026-12-03 | 3.6893 | 3.2910 | -0.3983 |
| sub-20261209 = p2_fusion (P2: gru_v8p2z11a + MP-SENet DNS + ZipEnhancer -> PESQ fusion post-filter) | 2026-12-09 | 3.8430 | 3.6179 | -0.2251 |

Round 2, gru_v8p2zw80 hidden 3.0931 vs our held-out sets (results/experiments.csv, exp/r2-ext d1dc567 rows and the
r2-prep 77001ec main.py row):

| set | n | zw80 PESQ | hidden - set |
|---|---|---|---|
| validation | 164 | 3.6393 | -0.5462 |
| val_remix | 328 | 3.4907 | -0.3976 |
| **G_unseen_test** | 328 | 3.1729 | **-0.0798** (closest) |
| G_multi_test | 164 | 2.7413 | +0.3518 |
| G_low | 328 | 2.3062 | +0.7869 |
| G_unseen2_test | 328 | 2.8019 | +0.2912 |
| G_unseen3_test | 328 | 2.7442 | +0.3489 |

The hidden set (all unseen noise sources) scores closest to G_unseen_test, about 0.08 below it; validation and
val_remix overstate the hidden score by 0.40-0.55. Treat G_unseen_test as the main predictor of the hidden score.
(G_unseen2_test row: exp/r2-ext 1e23763; G_unseen3_test row: exp/r2-ideas de244ad.)

Second calibration point (exp/r2-ideas A0, docs/exp_r2_ideas.md): MossFormerGAN_SE_16K zero-shot (ClearerVoice-Studio,
README demo path), the entry of 3조 and 5조 (identical hidden 2.7689). Reproduced only on sets that are not likely in
its (undocumented, "open-source and private") training data:

| set | n | zw80 | MossFormerGAN | hidden - set, zw80 (3.0931) | hidden - set, MossFormerGAN (2.7689) | difference (MGAN - zw80) |
|---|---|---|---|---|---|---|
| validation | 164 | 3.6393 | 3.1351 | -0.5462 | -0.3662 | +0.1800 |
| G_unseen3_test | 328 | 2.7442 | 2.3065 | +0.3489 | +0.4624 | +0.1135 |

The offsets are not shared: the zw80 - MossFormerGAN gap is 0.324 on the hidden test, 0.438 on G_unseen3_test and
0.504 on validation, so both sets overstate gaps between models (G_unseen3_test less so). Not measured for
MossFormerGAN: G_unseen_test, G_unseen2_test, G_multi_test (DEMAND / freesound-derived noise, likely or possibly in
its training data).

Three-point calibration (added 2026-12-07 with the z11a hidden score). Set scores: results/experiments.csv
(z11a: validation and G_unseen_test exp/r2-aug b11e334, G_unseen3_test exp/r2-final c35637c; zw80 and MossFormerGAN
as above). Offset = hidden - set.

| model (submission) | validation | G_unseen_test | G_unseen3_test | hidden | offset validation | offset G_unseen_test | offset G_unseen3_test |
|---|---|---|---|---|---|---|---|
| MossFormerGAN_SE_16K (3조 / 5조 entry) | 3.1351 | not measured | 2.3065 | 2.7689 | -0.3662 | - | +0.4624 |
| gru_v8p2zw80 (sub-20261129) | 3.6393 | 3.1729 | 2.7442 | 3.0931 | -0.5462 | -0.0798 | +0.3489 |
| gru_v8p2z11a (sub-20261203) | 3.6893 | 3.3283 | 2.8637 | 3.2910 | -0.3983 | -0.0373 | +0.4273 |

Hidden gain / set gain (two-point ratios):

| pair | hidden delta | G_unseen3_test delta | ratio (G_unseen3_test) | G_unseen_test delta | ratio (G_unseen_test) | validation delta | ratio (validation) |
|---|---|---|---|---|---|---|---|
| zw80 -> z11a (same model family) | +0.1979 | +0.1195 | **1.66** | +0.1554 | 1.27 | +0.0500 | 3.96 |
| MossFormerGAN -> zw80 (across families) | +0.3242 | +0.4377 | **0.74** | - | - | +0.5042 | 0.64 |

Within our model family the hidden gain was about 1.65x the G_unseen3_test gain (and 1.27x the G_unseen_test gain),
while across families it shrank to about 0.74x. Each ratio rests on one pair of submissions, so 0.74x (the rule's
"expected hidden effect") is a conservative estimate for a change inside our GRU family; G_unseen_test stays the closest
absolute predictor (offset -0.08 for zw80, -0.04 for z11a).

## Notes

- A round-1 team reached 2.0975 with classical DSP, so classical headroom above our current best (1.9497) likely exists.
