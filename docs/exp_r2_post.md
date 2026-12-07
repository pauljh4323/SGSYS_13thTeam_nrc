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
