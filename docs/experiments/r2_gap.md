# exp/r2-gap: GAP-URGENet Predictor (TF-GridNet) as a 4th input to the P2 fusion + PESQ post-filter

Status: rule fixed 2026-12-10 before any GAP PESQ result (331acda). Result 2026-12-10: **STAGE 1 FAIL -> stopped; stage 2 not run.**
Candidate stays P2 (tag sub-20261209, r2-ready 5ba0ca1).
Branch exp/r2-gap = r2-prep 7165ff6 + eval code from exp/r2-shape 592fbf6 (gen splits, --pred-dir). r2-prep and the
submission repo are not changed. No export from this branch.

## Idea source
Team 4 public repo (jh5235/LLM_SAS, tag submission-4) is the idea source only: they submitted the GAP-URGENet Predictor
zero-shot + a fixed shaping filter. Their numbers (hidden 3.5565, raw validation 3.534 after the istft length fix) are
hypotheses, not re-measured facts. Nothing of theirs is used: code and weights come from the official GAP-URGENet release.

## Source (official release)
- Paper: X. Rong, Y. Wang, Z. Wang, J. Lu, "GAP-URGENet: A Generative-Predictive Fusion Framework for Universal Speech Enhancement", arXiv:2604.01832, 2026 (ICASSP 2026 URGENT Challenge, track 1).
- Code: https://github.com/Xiaobin-Rong/gap-urgenet @ fbf467378fbfd27dd8fd8d0318c05a98eb926705 (2026-08-08), MIT
  (LICENSE); the predictor file is adapted by the authors from ESPnet tfgridnetv3_separator.py, Apache-2.0 (licenses/LICENSE_espnet).
- Weights: https://huggingface.co/Xiaobin-Rong/gap-urgenet @ f1916ff86b83777e2c3e7ecae8752a04b8d88d41, `Predictor.pt`
  (88,469,158 bytes, sha256 1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866; keys model + cfg, 446 tensors,
  22,087,196 params, fp32). Only the predictive branch is used (not the generative branch, PostNet or vocoder).
- Vendored: src/nrc/ext/gap/ (tfgridnet.py + LICENSE + LICENSE_espnet + SOURCE.md); changes in SOURCE.md.

## Rule (fixed before any GAP result)
### Stage 1: zero-shot screen (inference on Colab T4; scoring local CPU with eval.py --pred-dir)
- GAP outputs (16-bit, ext_infer write) for G_unseen3_dev (328) and validation (164); Colab outputs must match local CPU
  outputs on 20 validation files (corr >= 0.995) before they are used.
- Report on both sets: raw PESQ / SNR of GAP, z11a, MP-SENet DNS, ZipEnhancer and P2 (cached outputs; P2 = outputs/r2post_p2);
  per-file Pearson correlation of GAP's PESQ with each P2 member's and with P2's; oracle gain = mean max(P2, GAP) - mean P2.
- **Stage-1 gate (G_unseen3_dev only): continue only if GAP raw PESQ >= max(MP-SENet DNS raw, ZipEnhancer raw) AND oracle
  gain vs P2 >= +0.03.** Otherwise stop and report; nothing goes further.
- Local CPU time of GAP alone: 20 validation files, one process, 4 threads, model load excluded.

### Stage 2 (only if stage 1 passes; Colab)
- GAP outputs for the P2 training mixtures (the r2-post cache, same mixtures) and for the gen sets.
- P2' = P2 recipe (src/nrc/models/postfilt.py, configs/post/p2.yaml, same cache, optimiser, steps 16,000 with eval every
  1000) with GAP as the 4th fusion candidate (fusion logit bias for GAP = 0, like MP-SENet / ZipEnhancer). Seeds 0 and 1.
- Checkpoint selection per seed on G_unseen3_dev only (max mean PESQ). Validation reported, not used.
- Gate on gen_test (each set scored once per seed, selected checkpoint only), vs P2, paired per file:
  - primary: pooled delta on G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test + G_low (1476 files) > 0 with
    z >= 2.5 **for both seeds**;
  - spread: per-noise-category and per-SNR deltas reported; leave-top-category-out pooled delta > 0;
  - secondary: val_remix delta >= -0.02, validation delta >= -0.03; level probe -30/-20/-10/0 dB range <= 0.02;
  - SNR reported, not gated.
- If it passes: CPU time per file of the full pipeline (P2 + GAP), estimate for 483 files, --z11a-only fallback still
  works, full e2e (fresh venv, torch 2.15.0 CPU, flat output/, 48000 samples, 16-bit, torch-pesq not importable, every
  weight file < 50 MB). No export.

## Weights: fp16 conversion (scripts/convert_gap_weights.py; logs/r2_gap/convert.log, fpcheck.log, fpcheck.csv)
- Release checkpoint: strict key match with the vendored class (446 tensors, 22,087,196 params; missing / unexpected none).
- weights/gap_predictor_fp16.pt: 44,316,975 B (42.3 MiB, < 50 MB), sha256 fa1189c9…48dd; torch.load(weights_only=True) OK.
  Weights: max |w16 − w32| 1.78e-3 (max |w| 5.09), max relative error 4.9e-4.
- Output, first 20 validation files (manifest order), local CPU (torch 2.14.1, 4 threads), both models float32 compute:
  max |y16 − y32| 1.7e-4 (full scale 1). PESQ (eval.py --pred-dir --head 20, 16-bit): fp16 3.6922 vs fp32 3.6922,
  **delta −0.0001**, max per-file |delta| 0.0014. SNR 23.11 vs 23.12 dB. No file has a zero last-128-sample tail (istft fix).
- **Local CPU time, GAP alone** (same run, fp16 model, model load excluded, one process, 4 threads, i5-1240P laptop):
  **30.1 s/file** mean (median 22.5, range 21.2–51.2; the slow files are the first 7 and last 3, i.e. machine state).
  For comparison P2 = 27.9 s/file in the promote e2e. P2 + GAP would be about 50–58 s/file, about 6.7–7.8 h for 483 files
  on this machine. Recorded now, before stage 1, as a feasibility caveat for stage 2 (not part of the gate).

## Stage 1 result (2026-12-10; logs/r2_gap/stage1.txt, device_check.txt, eval_*.log)
Colab T4 (torch 2.14.1+cu130, TF32 off) wrote the GAP outputs. Device check vs local CPU fp16 on 20 validation files:
correlation 1.000000, max 1 LSB (both the notebook's check folder and the validation run). All PESQ from eval.py --pred-dir
(16-bit outputs, pesq 0.0.4). Members are the cached outputs of exp/r2-post. z11a validation was re-scored from its cached
16-bit outputs (3.6893, same as the exp/r2-post table).

| system | G_unseen3_dev PESQ / SNR | corr(PESQ_GAP, ·) | GAP − system (z) | validation PESQ / SNR | corr | GAP − system (z) |
|---|---|---|---|---|---|---|
| **GAP Predictor (zero-shot)** | **2.5158** / +14.13 | 1 | | **3.5342** / +21.80 | 1 | |
| z11a | 2.7362 / +0.06 | 0.888 | −0.220 (−10.7) | 3.6893 / −0.15 | 0.831 | −0.155 (−5.1) |
| MP-SENet DNS | 2.1835 / +11.63 | 0.928 | +0.332 (+20.5) | 3.1758 / +18.23 | 0.892 | +0.359 (+13.3) |
| ZipEnhancer | 2.1556 / +2.22 | 0.904 | +0.360 (+19.1) | 3.0803 / +2.80 | 0.835 | +0.454 (+12.9) |
| P2 | 3.0054 / +0.10 | 0.871 | −0.490 (−22.1) | 3.8437 / −0.02 | 0.820 | −0.310 (−9.7) |
| **oracle max(P2, GAP) − P2** | **+0.0260 ± 0.0071** (GAP > P2 on 27/328) | | | +0.0391 ± 0.0067 (42/164) | | |
| (ref.) oracle best-of-4 members − best-of-3 | +0.046 | | | +0.065 | | |

- GAP's raw validation 3.5342 reproduces team 4's reported 3.534 (with the istft fix). GAP is the best pretrained member
  (+0.33 to +0.45 over MP-SENet / ZipEnhancer) and has the highest SNR. It is still below z11a and far below P2.
- Per-file PESQ of GAP correlates 0.87 (G3 dev) / 0.82 (validation) with P2's. GAP rarely beats P2, and only by a small
  margin: an oracle picking the better of the two per file gains +0.026 on G3 dev.
- Oracle per SNR on G3 dev: −5 dB +0.040, 0 dB +0.006, +5 dB +0.024, +10 dB +0.034. No SNR band where GAP is clearly
  complementary.

**Stage-1 gate (G_unseen3_dev):** GAP raw 2.5158 >= max(MP-SENet DNS, ZipEnhancer) 2.1835: PASS; oracle gain vs P2
+0.0260 >= +0.03: **FAIL**. **Stage 1 FAIL: stopped as the rule requires.** Stage 2 (GAP outputs for the training mixtures,
4-input fusion retrain, seeds 0 / 1, gen_test gate) was not run, and no gen_test set was touched.

Notes for the team / report:
- The oracle is an upper bound on what a per-file switch could gain. A learned per-bin fusion can in principle do better
  (the member oracle, best-of-4 − best-of-3, is +0.046), but the rule's threshold was fixed beforehand and it failed.
  The margin is small (0.004 under the threshold, SE 0.007), so this is "not enough evidence of complementarity", not
  "proven useless".
- Cost is the stronger argument against it anyway: GAP alone is 30.1 s/file on the local CPU (more than all of P2,
  27.9 s/file). P2 + GAP would be about 7 h for 483 files on this laptop.
- Team 4's hidden 3.5565 comes from GAP + shaping. Our exp/r2-shape result fits that: fixed shaping helps plain enhancer
  outputs by +0.5-0.6, but P2's PESQ-trained post-filter already absorbs it.
