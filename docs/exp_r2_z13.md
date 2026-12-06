# exp/r2-z13: last round-2 run, gru_v8p2z11a + B1 stationary coloured noise (two seeds)

Branch exp/r2-z13 = r2-prep (1c6c24a) fast-forwarded to exp/r2-final (a576da5). r2-prep itself holds no training code,
and exp/r2-final is r2-prep plus the training code and the z12 results. gru_v8p2z11a + rms_norm stays final unless z13
passes the rule below.

## Rule (CLAUDE.md "Round-2 imported-idea rule", fixed 2026-12-06 before any z13 training)
- Primary: the pooled paired PESQ delta vs gru_v8p2z11a on G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test
  (1148 files) must be > 0 with z ≥ 2.5 for **both** seeds (backlog S1).
- Secondary, for each seed: validation ≥ −0.03, val_remix ≥ −0.02, G_low ≥ −0.03, level probe flat (−30/−20/−10/0 dB,
  range ≤ 0.02), and a full e2e PASS.
- Checkpoint selection uses validation and gen dev only, as in z11a. The expected hidden effect is reported as
  0.74 × the G_unseen3_test delta.
- If both seeds pass, the team picks one. Otherwise z11a stays final. There is no WiSE-FT and no extra seed.

## Task 1: magnitude compression (C5)
Compression is already used, so C5 is **not** added.
- The input feature is log1p|X| (src/nrc/models/gru_mask.py `features`), a log compression normalised per bin with the
  train statistics stored in the z11a weights.
- The regression loss is the compressed spectral loss with c = 0.3 (`train.compress: 0.3`, Braun & Tashev 2021).
- Switching the input to |X|^0.3 would also invalidate the feature statistics and the first layer of the z11a init.

## Task 2: B1 stationary coloured noise (src/nrc/data/synth.py `stationary_noise`, src/nrc/data/remix.py ext_mix `p_stat`)
- **Generator.** Gaussian noise shaped to a power spectrum of 1/f^beta, flat below 50 Hz, at unit RMS:
  - with p 0.5, one of white / pink / brown / blue (beta 0 / 1 / 2 / −1), chosen uniformly;
  - otherwise a random tilt with beta ~ U(−1, 2).
- **Level variation.** A slowly varying gain of 10^(A sin(2π r t + φ) / 20), with A ~ U(0, 3) dB and r ~ U(0.2, 2) Hz.
- **Mixing.** With p_stat = 0.15 per mixture, after the noise and any second noise are built:
  - with p 0.5 (`stat_p_replace`) the B1 noise replaces the noise;
  - otherwise it is added at U(−10, 0) dB relative to the noise.
  The mixture SNR is then U(−5, 15) dB instead of the usual U(−10, 20) dB. The peak guard and rms_norm are unchanged.
- **Overlap with z11a.** z11a's p_syn already holds a "coloured" kind with the same 1/f^b family, but it fires on only
  about 0.15 / 6 of noise draws. It has no slow gain, does not replace a built noise, and uses the full SNR range.
  B1 adds about 15 % of mixtures that are stationary or broadband and low-SNR, the weak spot of z11a (G_low NOISEX
  stationary 1.64–1.82 PESQ, babble 2.44–2.73).
- **Default off.** With p_stat = 0 no random number is drawn, so the z11a batch stream is bit-identical (tested).

## Task 3: configs and notebook
- configs/dl/gru_v8p2z13a.yaml (seed 0) and gru_v8p2z13b.yaml (seed 1) are gru_v8p2z11a.yaml with three changes:
  - init_from weights/gru_v8p2z11a.pt;
  - the B1 keys under ext_mix (p_stat 0.15, stat_p_replace 0.5, stat_add_rel_db [−10, 0], stat_snr_db [−5, 15]);
  - their own weights path.
- Everything else is the same as z11a:
  - package nrc_ext_z10 with the six corpora, p_syn 0.15 and p_shape 0.5;
  - constant lr 5e-5, 300 epochs, patience 20 validation points;
  - the same four selection sets (validation, gen_unseen_dev, gen_multi_dev, gen_unseen2_dev).
- notebooks/colab_train.ipynb:
  - clones exp/r2-z13;
  - CONFIGS defaults to z13a (account A), and account B sets it to z13b;
  - PACKAGES maps both configs to nrc_ext_z10, which already contains the three gen dev sets;
  - checkpoints go to MyDrive/nrc_ckpt/gru_v8p2z13{a,b}/;
  - `--resume` and fail-loud behaviour are unchanged.

## Task 4: checks
- tests/test_stat_noise.py, 5/5 pass:
  - the fitted spectral slope is within 0.1 of −beta for beta in {−1, 0, 1, 2, 0.37, 1.6};
  - the level is unit RMS, and the slow-gain envelope stays within ±depth and reaches it;
  - colour rates and the seed check are as expected;
  - through ext_mix, mixture SNR = the drawn U(−5, 15) dB within 0.1 dB, output RMS = the rms_norm target,
    the fire rate is about 0.15, and both modes occur;
  - in the replace mode the noise slope is close to −beta;
  - p_stat 0 gives an identical stream, and bad options are rejected.
- Regression tests pass: tests/test_ext_mix.py 5/5, test_aug, test_dmix, test_caug.
- CPU smoke run, logs/r2_z13/smoke_z13a.txt (git-ignored): train_dpesq.py on z13a, 2 steps on the local nrc_ext_z10 with
  8-file selection subsets. It initialised from z11a with all keys matching, and the loss was finite
  (0.442 / 0.501).

## Results (2026-12-07)
Evals: scripts/eval.py, in-memory 16-bit, `--jobs 1 --resume` (scripts/gen/run_r2_z13_queue.sh), rows at 6674ed1.
Paired: scripts/gen/r2_z13_paired.py -> logs/r2_z13/paired_z13a.txt, logs/r2_z13/paired_z13b_partial.txt.
- z13a gen_low segfaulted once inside `conda run` (exit 139, as in z12) and completed on `--resume`.
- The queue was then stopped by the host for memory pressure while z13b gen_unseen3_test was running (57/328 files).
  The orphan eval.py was killed and checked gone.
- z13b is still missing gen_unseen3_test, gen_multi_test, gen_low and the probe. They cannot change the decision
  (the rule needs both seeds), so the queue was not restarted.

### Training (logs/train_log_v8p2z13{a,b}.csv; selection = mean of validation + 3 gen dev sets, in-training eval)
Both weights load with `torch.load(..., weights_only=True)`, and their keys equal z11a's.
- **z13a** (seed 0): epoch 2 selection 3.1122 (val 3.684), then best at epoch 16 (selection 3.1334: val 3.702,
  unseen_dev 3.183, multi_dev 2.750, unseen2_dev 2.899). Early stop at epoch 56; no rise after epoch 16.
- **z13b** (seed 1): epoch 2 selection 3.1212 (val 3.687), then best at epoch 18 (selection 3.1345: val 3.698,
  unseen_dev 3.195, multi_dev 2.757, unseen2_dev 2.888). Early stop at epoch 58.
  - From epoch 46 training collapsed: train PESQ-MOS fell from 3.51 to 3.10, and val dropped to 3.604, then 2.775,
    then 2.245 at epoch 58.
  - The selected epoch-18 checkpoint is from before the collapse.

### Test (PESQ; delta vs z11a ± SE (z))
| set | z11a | z13a | z13b (partial) |
|---|---|---|---|
| validation | 3.6893 | 3.7020 (+0.0127 ± 0.0049, +2.6) | 3.6976 (+0.0083 ± 0.0051, +1.6) |
| val_remix | 3.5459 | 3.5471 (+0.0011 ± 0.0049, +0.2) | 3.5458 (-0.0002 ± 0.0062, -0.0) |
| G_unseen_test | 3.3283 | 3.3330 (+0.0047 ± 0.0049, +1.0) | 3.3299 (+0.0016 ± 0.0044, +0.4) |
| G_unseen2_test | 2.9625 | 2.9598 (-0.0027 ± 0.0066, -0.4) | 2.9585 (-0.0040 ± 0.0058, -0.7) |
| G_unseen3_test | 2.8637 | 2.8723 (+0.0086 ± 0.0062, +1.4) | not run |
| G_multi_test | 2.9182 | 2.9203 (+0.0021 ± 0.0115, +0.2) | not run |
| G_low | 2.3348 | 2.3348 (-0.0000 ± 0.0094, -0.0) | not run |
| **pooled primary (1148)** | 3.0324 | 3.0358: **+0.0033 ± 0.0034, z +0.98** | not run |
| expected hidden (0.74 x G3 delta, two-point estimate) | | +0.006 ± 0.005 | |
| probe -30/-20/-10/0 dB range | | 0.0000 | not run |
| rule | | **FAIL (primary z < 2.5)** | (moot) |

SNR (dB, validation): z13a -0.17, z13b -0.13 (z11a -0.15).
- z13a's G_low mean equals z11a's to four decimals by chance; the per-file scores differ (mean |delta| 0.099).
- Seed difference z13b - z13a: validation -0.0044 (z -0.8), val_remix -0.0013 (z -0.2), G_unseen_test -0.0031
  (z -0.6), G_unseen2_test -0.0013 (z -0.2). The seeds do not differ.

### Per noise group / scene (z13a, delta vs z11a)
Groups are rule-based on noise_category; see the r2_z13_paired.py docstring.
- **Pooled primary (1148)**:
  - babble +0.0128 (z 2.3, n 359);
  - stationary -0.0005 (z -0.1, n 361);
  - impulsive -0.0002 (z -0.0, n 109);
  - other -0.0018 (z -0.2, n 319).
- **Stationary, the B1 target.** No gain on the unseen sets. The only small gains are in-domain: validation stationary
  +0.010 (z 1.7), and validation 15 dB +0.021 (z 2.7).
- **G_low (NOISEX + Nonspeech, -10 / -5 dB): flat overall.**
  - Up: vehicle_interior +0.093 (z 3.9), destroyer_operations +0.11 (z 1.1), factory +0.055 (z 1.2).
  - Down: aircraft_cockpit -0.057 (z -1.6), wind -0.044 (z -1.8), broadband_noise -0.035 (z -0.8), military_vehicle
    -0.032 (z -1.4).
- **G_unseen3_test.** TAU +0.015 (z 1.9), CochlScene +0.002. This is where the babble gain comes from.

### Decision
z13a fails the primary (pooled z +0.98 < 2.5), so the both-seeds rule fails whatever z13b's remaining sets show.
- gru_v8p2z11a + rms_norm stays final.
- Unchanged: r2-prep, configs/submission.yaml, tag r2-ready and the submission repo.
- The z13 weights stay on exp/r2-z13 for the record.
- B1 stationary noise in fine-tuning does not move the unseen stationary scenes. Its small effect shows up as a babble /
  TAU gain instead.
