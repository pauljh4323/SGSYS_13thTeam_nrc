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

## Results
Pending (Colab).
