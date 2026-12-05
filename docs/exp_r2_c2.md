# exp/r2-c2: per-file hard selector among z11a / z12a / z12b / z12b_swa (no training of the four models)

Branch exp/r2-c2 from exp/r2-combo (5938840). Motivation: docs/exp_r2_combo.md "z12 combo step". The all-four oracle on
G_unseen3_dev is +0.0753, but the A1 waveform mix lost PESQ at every weight, so C2 selects one whole output per file and does not blend.
Candidate stays gru_v8p2z11a + rms_norm unless the team decides otherwise after this doc.

## Rule (CLAUDE.md "Round-2 C2 rule", fixed 2026-12-06 before any selector result)
**Data separation**
- Selector training set `c2_train` (scripts/gen/make_c2_train.py, seed 2031): 4000 mixtures of 3 s. Clean speech comes from the
  challenge train split (1296 files, 36 speakers). Noise comes from the train_pool lists of the 8 external corpora (splits/gen/<corpus>_train_pool.txt:
  DEMAND, ESC-50, MUSAN, WHAM!, UrbanSound8K, FSD50K, CochlScene, TAU), with the corpus uniform, activity extraction as in make_gen_sets.py,
  75 % one noise and 25 % two noises from two different corpora (equal power), SNR uniform −5..15 dB, and the mix (and clean) scaled by a gain
  uniform in −30..0 dB (level variation as in the probe), peak guard 0.99, 16-bit.
- Validation, val_remix, G_low and every gen dev/test file are never used to fit anything.
- Gen dev sets (G_unseen3_dev, G_unseen_dev, G_unseen2_dev, G_multi_dev) are used only to choose tau and the feature set. The gen test sets
  (and validation, val_remix, G_low, probe) are used only for the gate.
- Known limitation, stated up front: all four models were trained on train_pool noise (z12a also on CochlScene/TAU train_pool, z11a not), so
  c2_train is in-domain for the models and the per-file differences may be distributed differently there than on unseen noise.
  The gen dev check is the guard against this.

**Targets**: the four models run via scripts/enhance.py (16-bit, cached, git-ignored), scored with scripts/eval.py --from-outputs;
target_k = PESQ_k − PESQ_z11a for k in {z12a, z12b, z12b_swa}. **Stop if the c2_train oracle (max over all four − z11a) < +0.04.**

**Features** (no clean audio; scripts/gen/c2_features.py): from the noisy input x and each output y_m (m = z11a, z12a, z12b, z12b_swa).
- Estimated input SNR 10 log10(|y_m|² / |x − y_m|²).
- Residual energy x − y_m per band relative to x (8 bands).
- Spectral flatness of x and y_m.
- Per-band log-energy difference y_k vs y_z11a (8 bands), after LS gain matching to y_z11a.
- Implied mask statistics |Y_m| / |X| (STFT 512 / 128; mean, std, fraction < 0.1, fraction > 0.9).
- Speech-activity ratio of y_z11a (frames above −40 dB re its loudest frame).
- Correlation and log-spectral distance between y_k and y_z11a.
- Input level (dBFS).

**Stage 1**
- Model: sklearn HistGradientBoostingRegressor (fit in env ext_cvs, sklearn 1.7.2; random_state 0, max_iter 300,
  learning_rate 0.05, max_leaf_nodes 15, l2_regularization 1.0), one per k.
- CV: 5-fold GroupKFold on c2_train, grouped by noise recording (primary noise file), reporting the correlation of predicted vs true delta.
- Final fit on all of c2_train, exported to JSON trees and run in numpy, with the numpy predictions checked equal to sklearn's.
- Selection: k* = argmax_k pred_k. Output y_k* if pred_k* > tau, else z11a.
- tau ∈ {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1}. Feature set ∈ {full, diff-only (only the k-vs-z11a features + input SNR/level)}.
  Both are picked together by the highest pooled mean gain over the 4 gen dev sets (1148 files).
- **Pass to the gate** only if the picked config gains ≥ +0.010 on G_unseen3_dev and > 0 on each of the other three gen dev sets.

**Stage 2** (only if stage 1 fails, once): small CNN (< 1 M params) on the log-mel of x and of y_k − y_z11a, trained on c2_train
(Colab T4 allowed, notebook resume, fail-loud), with the same selection, tau grid and pass condition. If it fails, close C2 and finalize z11a.

**Gate** = CLAUDE.md combo rule.
- Primary: G_unseen3_test paired delta vs z11a > 0 with z ≥ 2.5, and pooled G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test > 0.
- Secondary: validation ≥ −0.03, val_remix ≥ −0.02, G_low ≥ −0.03, level probe −30/−20/−10/0 dB range ≤ 0.02.
- Expected hidden effect = 0.74 × G_unseen3_test delta. Report selection rates per model, per corpus and per SNR.

**Feasibility**: the four models + selector in a main.py path ≤ 1 h CPU wall for 483 files, each weight file < 50 MB,
torch 2.15.0 CPU, weights_only=True, selector as JSON + numpy (no pickle). No promotion here: the team decides.

## Stage-2 design (fixed 2026-12-06 after the stage-1 FAIL and before any stage-2 result; scripts/gen/c2_cnn.py)
- Input per (file, k): 2 channels, log-mel of x and log-mel(y'_k) − log-mel(y'_z11a). y' = LS gain matched to x; 40 mel bands,
  STFT 512 / hop 256 (189 frames for 3 s), log10 power. Model id k as a one-hot.
- One shared CNN for all three k: conv 2→16→32→64→64 (3×3, BN, ReLU, 2×2 max-pool after the first three),
  global mean + max pool, concat one-hot k, MLP 131→64→1. About 0.07 M params (< 1 M).
- Input normalisation: x and the pooled d channels each standardised with c2_train (fold-train) mean/std. Batches are built on the fly from the float16 cache (low memory).
- Training: target 10 × (PESQ_k − PESQ_z11a), Huber loss (δ 1), Adam lr 1e-3, weight decay 1e-4, batch 64, 20 epochs, seed 0,
  no early stopping, CPU (env nrc, 4 threads).
- 5-fold GroupKFold by noise recording (same greedy size-balanced algorithm as sklearn, numpy port) for the CV correlation and CV selection gain, then the final fit on all of c2_train.
- Weights in outputs/c2/cnn.pt as a state_dict (loaded with weights_only=True).
- Selection and pass condition as stage 1 (tau grid picked by pooled 4-set gen-dev gain; no feature-set choice).

## Results: dataset and stage 1 (logs/r2_c2/: make_train.txt, queue.txt, features.txt, fit.txt, select_dev.txt)
- c2_train: 4000 files from 35 speakers (1225 clean files), 3106 noise recordings, 989 two-noise mixes, 41 peak-guarded.
  The four models (enhance.py, 16-bit) were scored with eval.py --from-outputs at clean hash 2ebe2f6, with 0 PESQ failures.
  Mean PESQ: z11a 3.3799, z12a 3.3872, z12b 3.3861, z12b_swa 3.3900.
- **c2_train oracle**: z11a+z12a +0.0403, z11a+z12b +0.0335, z11a+z12b_swa +0.0406, **all four +0.0660** (≥ +0.04, so continue).
  This is close to gen dev (+0.058 to +0.075).
- z12b_swa was re-scored from 16-bit WAVs on all 4 gen dev sets so that every model uses the same path. The means are identical to
  the earlier eval CSVs (G_unseen3_dev 2.7159, G_unseen_dev 3.1797, G_unseen2_dev 2.8883, G_multi_dev 2.7501).
- Stage 1 (HGB, 131 non-intrusive features; JSON trees, numpy predictor identical to sklearn, max |diff| 0):
  - CV on c2_train (GroupKFold by noise recording), corr(pred, true delta):
    - full: z12a 0.203, z12b 0.114, z12b_swa 0.142
    - diff: z12a 0.246, z12b 0.162, z12b_swa 0.173
  - CV selection gain on c2_train is about +0.015 for tau 0–0.01. Always choosing z12b_swa there would give +0.010.
  - Top features by split gain (full): d_res_z12b_2 (residual 500–1000 Hz, z12b − z11a), vad, db_z12a_2, corr_z12b_swa, db_z12b_swa_1.
  - Gen dev correlation of predicted vs true delta is near zero: −0.23 to +0.38, and only z12b_swa is positive on every set.
    The c2_train relationship does not carry over to held-out noise recordings.
  - Picked on pooled gen dev: diff features, tau 0.01, pooled +0.0026.

    | set | gain vs z11a ± SE (z) | selected z11a / z12a / z12b / z12b_swa |
    |---|---|---|
    | G_unseen3_dev | +0.0077 ± 0.0074 (z 1.0) | 0.22 / 0.26 / 0.31 / 0.21 |
    | G_unseen_dev | +0.0019 ± 0.0064 (z 0.3) | 0.25 / 0.27 / 0.26 / 0.22 |
    | G_unseen2_dev | +0.0026 ± 0.0064 (z 0.4) | 0.23 / 0.31 / 0.22 / 0.24 |
    | G_multi_dev | −0.0059 ± 0.0096 (z −0.6) | 0.27 / 0.24 / 0.29 / 0.20 |

  - **Stage 1: FAIL.** The best of the 14 configs on G_unseen3_dev (+0.0086, full/diff × tau) is also below +0.010, so stage 2 is tried.

## Stage-2 early stop (added 2026-12-06 before any stage-2 training; stricter than the rule)
If the 5-fold CV correlation of predicted vs true delta on c2_train is < 0.30 for all three targets (z12a, z12b, z12b_swa),
skip the final fit and the dev check and close C2. Otherwise continue exactly as the fixed rule says (dev gain ≥ +0.010 on
G_unseen3_dev and > 0 on the other three gen dev sets, then the gate).

## Results: stage 2 (logs/r2_c2/cnn_cv_fold1..5.txt) and decision
- The CNN (69 k params) was trained per fold in foreground steps of about 9–10 min each on CPU. Free memory before each step was 4.6–5.1 GB.
  The first attempt had been stopped by the host for low memory before fold 1; training was then changed to build batches on the fly.
- **5-fold CV corr(pred, true delta) on c2_train: z12a 0.223, z12b 0.152, z12b_swa 0.187.** All three are below 0.30, so the
  early stop applies: no final fit, no dev check, no gate, no test set. The CV selection gain on c2_train was +0.012 at tau 0, which is
  below the +0.010 that always choosing z12b_swa already gives there.
- **C2 closed. gru_v8p2z11a + rms_norm is final unless the team decides otherwise** (recorded in CLAUDE.md).

## Why per-file selection did not transfer
1. **The per-file differences are mostly noise for a non-intrusive predictor.** On c2_train each z12 model's delta vs z11a has an SD
   of 0.14–0.16 PESQ, but the median |delta| is only 0.03–0.04, and the mean is +0.007 to +0.010. The four models are siblings
   (per-file corr 0.96–0.98), so their outputs differ by small spectral details. PESQ's preference between them depends on the clean reference,
   which the selector cannot see. Neither hand-made features (CV corr 0.11–0.25) nor a CNN on log-mel differences (0.15–0.22) explains more than
   about 6 % of the variance.
2. **What little was learned did not survive unseen noise.** The stage-1 correlation fell from 0.11–0.25 (CV, held-out recordings of the same
   corpora) to −0.23..+0.38 on the gen dev sets, with only z12b_swa positive on every set. The 4-set pooled gain at the best tau was
   +0.0026, and G_multi_dev was negative.
3. **c2_train is in-domain for the models.** All four were trained on train_pool noise (and z12a also on CochlScene/TAU train_pool), which
   changes who wins where compared with held-out noise. This was stated in the rule as a known limitation. The gen dev check confirmed it matters.
4. **The oracle is not reachable.** About half the files favour each model, by small and unpredictable margins. A selector without
   clean audio can capture only the part explained by its inputs, and here that is close to zero. The same result appeared with the external models (exp/r2-combo C4)
   and with blending (A1).

Weights (not promoted, git-ignored): outputs/c2/gbm_{full,diff}.json 1.4 MB each (JSON trees, numpy predictor). The CNN final fit was not made.
CPU feasibility was not measured because no stage passed (the four models alone take about 0.2 s/file each, under 7 min for 483 files).
