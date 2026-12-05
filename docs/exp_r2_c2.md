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
