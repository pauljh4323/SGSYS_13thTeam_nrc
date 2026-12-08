# exp/r2-post: PESQ-trained post-filter on top of z11a (team 10 round-3 idea)

Status: rule fixed 2026-12-07 before any post-filter result (P0, P1 or P2). Candidate stays gru_v8p2z11a + rms_norm.
Branch exp/r2-post = r2-prep + exp/r2-combo (ext_infer backends, cached MP-SENet DNS / ZipEnhancer outputs).

## Idea source
Team 10 public repo HDS-program/deep-learning-noise-reduction-challenge, tag submission-3b (commit 09d31fb), see
docs/scouting_2026-12-07.md. Their claims (validation 3.29 -> 3.88, held-out train-noise 3.28 -> 3.82) are hypotheses,
not re-measured facts. The repo has **no licence file**: their code and weights may not be redistributed, so P0 is a
diagnostic only and nothing of theirs goes into our code or weights.

## Rule (fixed before any result)
- Variants: P0 = team 10's released post-filters (postnet_v2 / v2aug / v3) run on z11a outputs, diagnostic only, never
  submitted. P1 = our post-filter on z11a output. P2 = our post-filter with learned per-bin softmax fusion of
  LS-gain-matched z11a, MP-SENet DNS (g_best_dns) and ZipEnhancer outputs, then the post-filter gain.
- Model (ours): input log-magnitude of the candidate output(s) and the noisy input, small 2D CNN (< 500 k params),
  output per-bin gain 2 x sigmoid in [0, 2] on the (fused) complex STFT. Loss = -torch-pesq WB MOS only; 0.1 x
  multi-resolution STFT L1 is added only if PESQ-only training diverges, and that is recorded here.
- Training data: about 8000 3 s mixtures from training clean speech + train noise + train_pool external noise,
  SNR -5..15 dB, single and two-noise, level-varied; z11a, MP-SENet DNS and ZipEnhancer outputs cached on Colab GPU.
  No validation / dev / test audio in training. z11a and the pretrained models are frozen.
- Selection on gen dev only: checkpoint (and P1 vs P2 settings) by G_unseen3_dev mean PESQ; validation reported for
  reference. Test sets are scored once, for the selected checkpoint of P1 and of P2.
- Gate vs z11a (per variant): primary = G_unseen3_test paired delta > 0 with z >= 2.5 AND pooled G_unseen_test +
  G_unseen2_test + G_unseen3_test + G_multi_test (1148 files) delta > 0; secondary = validation delta >= -0.03,
  val_remix >= -0.02, G_low >= -0.03, level probe -30/-20/-10/0 dB flat (range <= 0.02).
- Feasibility: every weight file < 50 MB, CPU wall for 483 x 3 s files (full main.py path) <= 1.5 h, offline,
  torch 2.15.0 CPU, torch.load(weights_only=True), every pretrained weight / corpus licence in docs/external_data.md.
- Report expected hidden effect as both 0.74 x (cross-family) and 1.66 x (within-family) G_unseen3_test delta.
- No promotion in this branch: the team decides from this document.

## Design (implementation notes, recorded before any P1/P2 training)
- **Finding before training:** z11a's output waveform is phase-decorrelated from the clean (median per-file waveform
  correlation 0.14 on G_unseen3_dev, vs 0.968 for MP-SENet DNS and 0.964 for ZipEnhancer; z11a SI-SDR −17.5 dB at PESQ
  2.736). Its polar mask was trained with a PESQ loss that ignores phase. A waveform LS gain therefore puts z11a at a
  median 0.19× the clean level (5–95 %: 0.10–0.34×) and is negative on 2 of 328 files. **So "LS gain matched" is
  computed on STFT magnitudes** (a_k = Σ|O_k||X| / Σ|O_k|², inside the model), which is phase-blind. The complex
  fusion in P2 keeps each candidate's own phase, so mixing z11a with a pretrained output inside a bin can cancel. The
  network can avoid this with near one-hot per-bin weights and the gain head (up to 2×). This is a known risk for P2.
- Model (`src/nrc/models/postfilt.py`, own code): features log|X|, log|A_k O_k| + per-file time means + learned frequency
  channel; 3×3 Conv2d 48 ch, input layer + 8 dilated residual layers (time dilation 1–16, frequency 1–4), PReLU; 1×1 head,
  zero-initialised: gain 2σ(g); for P2, softmax fusion logits with bias (3, 0, 0) (z11a weight 0.91 at init). At init P1
  returns exactly z11a (STFT round trip, test). The output is scaled back to z11a's own output level (rms_norm level),
  so SNR stays comparable with z11a's; with the noisy-RMS normalisation the chain is level-invariant up to input quantisation. Params: P1 169,218, P2 171,093 (0.68 MB fp32).
- Loss: −mean torch-pesq MOS (src/nrc/tpesq.py, no torchaudio) in the noisy-RMS-normalised domain.
  `lambda_mrstft` = 0 unless PESQ-only diverges.
- Cache (`scripts/r2_post_data.py`, seed 20261207, 32 chunks × 250): RemixData ext_mix, clean = challenge train only
  (p_libri 0); noise = nrc_ext_z10 train_pool of 6 corpora (p 0.6) or challenge train noise, p_syn 0.15, p_shape 0.5,
  second noise p 0.3 at −10..0 dB; SNR U(−5, 15); clean speed p 0.5 (0.9–1.1) and EQ p 0.5 (±6 dB); level U(−35, +5) dB,
  then a 0.99 peak guard and 16-bit mixture. CochlScene / TAU are excluded so G_unseen3 stays an unseen family.
  logs/noise_check.csv is not used, as in z11a's Colab training.
- Training (`scripts/train_post.py`, configs/post/p1.yaml, p2.yaml): Adam 3e-4 → 3e-5 cosine, batch 8, 16,000 steps,
  grad clip 5. Every 1000 steps: G_unseen3_dev (selection) and validation (reference). Both run with the inference code
  (16-bit output, pesq 0.0.4 WB) on the cached dev outputs (nrc_post package). best.pt = max G_unseen3_dev.
- Colab: notebooks/colab_post.ipynb. Check stage: Colab z11a, MP-SENet and ZipEnhancer must match our cached CPU
  outputs (corr ≥ 0.995) before the cache is built. ZipEnhancer runs in its own venv (modelscope 1.20.1, torch 2.5.1).
- Eval: scripts/gen/r2_post_infer.py (z11a in-process + post-filter; P2 uses cached ext outputs), eval.py --pred-dir,
  scripts/gen/r2_post_paired.py (gate).

## P0 (diagnostic only): team 10's post-filters on z11a (logs/r2_post/p0.txt)
Their nets (v2 / v2aug: 6 input channels, v3: 7) got the LS-projected z11a output in every model slot and as the
ensemble, as in their `combine()`. Scored with eval.py --pred-dir (16-bit). Rows at 8ce52ea-dirty: docs-only working-tree
changes, code = 8ce52ea.

| set (z11a) | v2 | v2aug | v3 | all (their combine) |
|---|---|---|---|---|
| G_unseen3_dev (2.7362) | 1.7564, −0.980 ± 0.032 | 1.9674, −0.769 ± 0.027 | 1.5947, −1.142 ± 0.034 | 1.8206, −0.916 ± 0.030 |
| validation (3.6893) | 2.1782, −1.511 ± 0.041 | 2.2889, −1.400 ± 0.038 | 2.0152, −1.674 ± 0.042 | 2.2126, −1.477 ± 0.040 |

All |z| > 28; at most 3.4 % of files improve. Their post-nets are tied to their 5-model ensemble input (in-phase
DNS-model outputs). On z11a's phase-decorrelated output they remove speech. This says nothing about whether a
post-filter trained on z11a's own output can help, and that is P1's question.

## P1 / P2 (interim, 2026-12-08)
- Interim: P2 (weights/post_p2.pt, step 1000) G_unseen3_test 3.1436 vs z11a 2.8637, paired delta +0.2799 ± 0.0107 (z +26.2, n 328); SNR +0.10 vs +0.06 dB. Remaining sets pending; no gate decision yet.
