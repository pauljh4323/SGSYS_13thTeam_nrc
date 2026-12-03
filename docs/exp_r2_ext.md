# exp/r2-ext: gru_v8p2z6a / gru_v8p2z6b (external clean speech + external noise) vs gru_v8p2z3e

**Status: 2026-11-28. Neither run is promoted. 2026-11-29: the WiSE-FT blend gru_v8p2zw80 (α 0.8 between z3e and z6a) is promoted. 2026-11-30: gru_v8p2z7w (zw80 widened to H 384 + ext_mix) is promoted over zw80. 2026-11-30 (later): gru_v8p2z8w (z7w widened to H 512) is promoted over z7w; see the last section.** Both pass the primary round-2 rule, with a pooled gen-test gain of about
+0.23 PESQ (z ≈ 16). Both fail two secondary rules: validation (−0.035 / −0.044 against the −0.03 bound) and val_remix
(−0.027 / −0.025 against −0.02). r2-prep, configs/submission.yaml, the r2-ready tag and the submission repo are unchanged.
The candidate is still gru_v8p2z3e + rms_norm.

The runs, configs, data and weights are as follows:
- Configs: configs/dl/gru_v8p2z6a.yaml (no EMA, seed 7) and configs/dl/gru_v8p2z6b.yaml (weight EMA 0.999, seed 8).
  - Both continue from z3e with fresh Adam at lr 5e-5, for 300 × 81 steps.
  - The data is ext_mix: LibriSpeech subset clean with p 0.5, external train_pool noise with p 0.6, SNR U[−10, 20] dB,
    and a second noise with p 0.3.
- Data and the use of each split: docs/external_data.md.
- Training ran on Colab (notebooks/colab_train.ipynb). Logs: logs/train_log_v8p2z6{a,b}.csv.
- Weights: weights/gru_v8p2z6{a,b}.pt. Both load with `torch.load(..., weights_only=True)`. The SHA-256 hashes are below.
- Metrics: scripts/eval.py (pesq 0.0.4 WB, 16-bit, rms_norm target_rms 0.079130, `--jobs 1 --resume`), with clean-hash rows at
  26f2d9a in results/experiments.csv.
- Paired analysis: `python scripts/gen/r2_ext_paired.py` > logs/r2_ext_paired.txt.

Full SHA-256:
- z6a `4036924485853988dccf5f6dbd2746d991ef5f35c9f97b944a3d4c953dc22f94`
- z6b `3caede88857dae33718a32d42ce64c60d8ae9e31fea4213682cdec72654e30ca`

## Training summary
Epoch 0 is z3e itself, scored with eval.py:
- val 3.6534;
- gen_unseen_dev 2.5773 and gen_multi_dev 2.0938, both new rows from this run;
- selection = mean of the three = 2.7748.

| run | best epoch (sel) | stopped | resumed | sel | val | G_unseen_dev | G_multi_dev | train64 | gap (train64 − val) |
|---|---|---|---|---|---|---|---|---|---|
| z3e (epoch 0) | – | – | – | 2.7748 | 3.6534 | 2.5773 | 2.0938 | ≈ 3.99 † | ≈ 0.33 † |
| z6a | 298 | 300 (budget, no early stop) | no ‡ | 3.0809 (+0.306) | 3.6179 (−0.036) | 3.0393 (+0.462) | 2.5853 (+0.492) | 3.9149 | 0.297 |
| z6b (EMA) | 288 | 300 (budget, no early stop) | no ‡ | 3.0791 (+0.304) | 3.6099 (−0.044) | 3.0387 (+0.461) | 2.5888 (+0.495) | 3.9221 | 0.312 |

† From z6b at epoch 2: its EMA weights are still about 85 % z3e, with val 3.6525, train64 3.9863 and gap 0.334.
‡ Epochs 1–300 are contiguous, with step +81 on every row and no duplicate epochs. The logs show no sign of a resume.

The training validator agrees exactly with eval.py on validation (3.6179 / 3.6099). In both runs the selection metric was
still rising at the end: the best epoch is near 300 and patience never fired. train64 *falls* by about 0.07, together with
val, so the dev gain is a shift of the training distribution away from the challenge data. It is not over-fitting.

## Results (eval.py; PESQ / SNR dB; paired Δ vs z3e ± SE (z))
| set | z3e | z6a | Δ z6a | z6b | Δ z6b |
|---|---|---|---|---|---|
| validation | 3.6534 / 1.21 | 3.6179 / 1.02 | −0.0354 ± 0.0071 (−5.0) | 3.6099 / 0.99 | −0.0435 ± 0.0076 (−5.7) |
| val 0 / 5 / 10 / 15 dB | 3.009 / 3.431 / 3.714 / 3.918 | 2.939 / 3.428 / 3.687 / 3.861 | −0.071 / −0.003 / −0.027 / −0.057 | 2.915 / 3.410 / 3.680 / 3.863 | −0.094 / −0.021 / −0.034 / −0.055 |
| val_remix | 3.4961 / 1.15 | 3.4691 / 0.97 | −0.0270 ± 0.0076 (−3.5) | 3.4709 / 0.97 | −0.0252 ± 0.0076 (−3.3) |
| G_unseen_test (328) | 2.8349 / 1.01 | 3.1875 / 0.85 | +0.3526 ± 0.0247 (+14.3) | 3.1938 / 0.90 | +0.3589 ± 0.0245 (+14.6) |
| G_multi_test (164) | 2.2402 / 0.78 | 2.7556 / 0.67 | +0.5154 ± 0.0364 (+14.1) | 2.7546 / 0.73 | +0.5145 ± 0.0353 (+14.6) |
| G_low (328) | 2.3114 / 0.39 | 2.2833 / 0.29 | −0.0280 ± 0.0063 (−4.5) | 2.2853 / 0.32 | −0.0261 ± 0.0067 (−3.9) |
| **pooled gen test (820)** | | | **+0.2329 ± 0.0147 (+15.8)** | | **+0.2360 ± 0.0146 (+16.2)** |
| probe −30/−20/−10/0 dB | 3.653 × 4 | 3.6179 × 4 (range 0) | | 3.6099 × 4 (range 0) | |

There were 0 PESQ failures. The G_low noisy-reference crash (docs/r2_gen_suite.md) did not occur, and every eval finished on its first attempt.

### Rule (CLAUDE.md round 2)
| criterion | z6a | z6b |
|---|---|---|
| primary: pooled gen Δ > 0, z ≥ 2 | pass (+0.233, z 15.8) | pass (+0.236, z 16.2) |
| validation Δ ≥ −0.03 | **fail** (−0.035) | **fail** (−0.044) |
| val_remix Δ ≥ −0.02 | **fail** (−0.027) | **fail** (−0.025) |
| probe flat (within 0.02) | pass (0.000) | pass (0.000) |
| **decision** | not promoted | not promoted |

### Breakdowns
- **Per corpus (Δ vs z3e).** Two patterns stand out:
  - The large gains are on ESC-50 and MUSAN noise. DEMAND gains little, but its test environments (TBUS, TCAR, TMETRO)
    are easy for z3e already (3.51).
  - z6b is slightly better on G_unseen DEMAND and on E+M. z6a is slightly better on ESC-50 and MUSAN alone.

  | set | corpus | z3e | Δ z6a | Δ z6b |
  |---|---|---|---|---|
  | G_unseen_test | DEMAND | 3.511 | +0.037 (z 1.7) | +0.056 (z 2.7) |
  | G_unseen_test | ESC-50 | 2.431 | +0.464 (z 12.6) | +0.471 (z 12.5) |
  | G_unseen_test | MUSAN | 2.557 | +0.559 (z 11.7) | +0.553 (z 11.5) |
  | G_multi_test | D+E | 2.304 | +0.505 (z 8.0) | +0.499 (z 8.0) |
  | G_multi_test | D+M | 2.564 | +0.484 (z 6.9) | +0.478 (z 7.1) |
  | G_multi_test | E+M | 1.845 | +0.558 (z 9.8) | +0.568 (z 10.7) |

- **Per SNR.** On G_unseen the gain is flat over −5 / 0 / 5 / 10 dB (+0.32 to +0.37). On the challenge noise, the loss
  is largest at 0 dB and 15 dB on validation, at 15 dB on val_remix (−0.06), and at both −5 and −10 dB on G_low
  (−0.02 to −0.03). So the regression is on the *challenge noise types* (NOISEX-92 + Hu) at every level. It is not tied
  to one SNR range.
- **Per speaker (validation, 5 speakers).** The delta is negative for all 5 speakers in both runs:
  - z6a: −0.003 (speaker015) to −0.078 (speaker016);
  - z6b: −0.001 to −0.081.
- **EMA effect (z6b − z6a, paired).** EMA is a wash:
  - validation −0.0081 ± 0.0041 (z −2.0);
  - val_remix +0.002 (z 0.3), G_unseen +0.006 (z 1.0), G_multi −0.001 (z −0.1) and G_low +0.002 (z 0.4).

  EMA gave a smoother selection curve, but no better weights at a fixed budget, and it was slightly worse on validation.

## Reading
1. External data generalises strongly. On noise no model of ours had seen, PESQ rises by +0.35 to +0.52, which is the
   largest gain of round 2 so far. The hidden test "includes noise types not in train/validation", so this matters.
2. The cost is −0.03 to −0.04 on the challenge noise distribution: validation, val_remix and G_low. With 60 % external
   noise and 50 % LibriSpeech clean speech, the challenge distribution makes up only about 20 % of the training pairs.
3. The current rule protects validation and val_remix, so both runs fail. Options for a next run are below. None of
   them has been run, and none of them changes the rule.
   - Lower p_ext_noise or p_libri, for example 0.3, to keep more challenge pairs.
   - Interpolate weights between z3e and z6a (`w = (1 − α) w_z3e + α w_z6a`, choosing α on train or dev, never on val_remix).
   - Add a train-subset term to `select_sets`, so that selection penalises the challenge-distribution drop.
   - Train longer: the selection metric was still rising at epoch 300.

## WiSE-FT blend z3e ↔ z6a (2026-11-29): gru_v8p2zw80 promoted
Weight-space interpolation (WiSE-FT, Wortsman et al. 2022). There is no training:
`theta = (1 − α) · z3e + α · z6a` over every float tensor of model_state, which includes the parameters and the
feat_mean / feat_std / norm buffers. The checkpoints have no non-float tensors.
- Script: scripts/wise_ft.py. It asserts identical keys, shapes, dtypes and model_cfg, blends in float64 and saves a
  gru_mask_v1 checkpoint that loads with `weights_only=True`. Its metadata records α and the SHA-256 of both ends.
- Sanity check (logs/wise_ft_sanity.txt): α 0 and α 1 give weights equal to z3e / z6a and bit-identical outputs on
  20/20 validation files (stratified subset, rms_norm inference).
- Configs: configs/dl/gru_v8p2zw{20..80}.yaml. Only weights/gru_v8p2zw80.pt is committed (SHA-256
  `9dfa8c7b6cfc642963466928bf223de0594e8ce9946a6c92c66f1808e609b002`). The other α are rebuilt with
  `python scripts/wise_ft.py --a weights/gru_v8p2z3e.pt --b weights/gru_v8p2z6a.pt --alpha 0.2 ... --out "weights/gru_v8p2zw{a}.pt"`.
- Metrics: eval.py (`--jobs 1 --resume`, rms_norm), with rows at d1dc567. Paired analysis: `python scripts/gen/r2_wise_paired.py dev|test 80`
  > logs/r2_wise_dev.txt / logs/r2_wise_test.txt.

**α selection rule, fixed before the sweep:** among the α with validation paired Δ ≥ −0.02, take the highest mean of
gen_unseen_dev and gen_multi_dev. The test sets were not used in the choice.

### Dev sweep (PESQ; paired Δ vs z3e)
| α | validation | G_unseen_dev | G_multi_dev | dev mean | val Δ ≥ −0.02 |
|---|---|---|---|---|---|
| 0 (z3e) | 3.6534 | 2.5773 | 2.0938 | 2.3356 | – |
| 0.2 | 3.6595 (+0.0062, z +4.0) | 2.7135 (+0.136) | 2.2411 (+0.147) | 2.4773 | yes |
| 0.3 | 3.6597 (+0.0063, z +3.0) | 2.7824 (+0.205) | 2.3182 (+0.224) | 2.5503 | yes |
| 0.4 | 3.6594 (+0.0060, z +2.2) | 2.8431 (+0.266) | 2.3940 (+0.300) | 2.6185 | yes |
| 0.5 | 3.6563 (+0.0029, z +0.9) | 2.9035 (+0.326) | 2.4552 (+0.361) | 2.6794 | yes |
| 0.6 | 3.6507 (−0.0027, z −0.6) | 2.9580 (+0.381) | 2.5042 (+0.410) | 2.7311 | yes |
| 0.7 | 3.6470 (−0.0063, z −1.4) | 2.9936 (+0.416) | 2.5398 (+0.446) | 2.7667 | yes |
| **0.8** | 3.6393 (−0.0141, z −2.6) | 3.0173 (+0.440) | 2.5611 (+0.467) | **2.7892** | yes → **chosen** |
| 1 (z6a) | 3.6179 (−0.0354) | 3.0393 (+0.462) | 2.5853 (+0.492) | 2.8123 | no |

The dev gain is close to linear in α, but the validation cost is convex: it stays ≥ 0 up to α 0.5. So α 0.8 keeps
95 % of z6a's dev gain at 40 % of its validation cost.

### Chosen α 0.8 vs z3e (eval.py; PESQ / SNR dB; paired Δ ± SE (z))
| set | z3e | gru_v8p2zw80 | Δ | (z6a Δ) |
|---|---|---|---|---|
| validation | 3.6534 / 1.20 | 3.6393 / 1.06 | −0.0141 ± 0.0054 (−2.6) | −0.0354 |
| val_remix | 3.4961 / 1.15 | 3.4907 / 1.01 | −0.0054 ± 0.0059 (−0.9) | −0.0270 |
| G_unseen_test (328) | 2.8349 / 1.01 | 3.1729 / 0.90 | +0.3380 ± 0.0230 (+14.7) | +0.3526 |
| G_multi_test (164) | 2.2402 / 0.78 | 2.7413 / 0.71 | +0.5011 ± 0.0350 (+14.3) | +0.5154 |
| G_low (328) | 2.3114 / 0.39 | 2.3062 / 0.32 | −0.0051 ± 0.0061 (−0.8) | −0.0280 |
| **pooled gen test (820)** | | | **+0.2334 ± 0.0138 (+16.9)** | +0.2329 |
| probe −30/−20/−10/0 dB | 3.653 × 4 | 3.6393 × 4 (range 0) | | |

There were 0 PESQ failures. The gen_low eval hit the known native pesq crash on the noisy reference score
(docs/r2_gen_suite.md) once, at file 88. `--resume` finished it on the first retry.

Per SNR, the remaining cost is at the edges: validation 0 dB −0.055 and 15 dB −0.028, and val_remix 15 dB −0.034.
At 5–10 dB the blend is level with or above z3e.

### Rule (CLAUDE.md round 2)
| criterion | gru_v8p2zw80 |
|---|---|
| primary: pooled gen Δ > 0, z ≥ 2 | pass (+0.233, z 16.9) |
| validation Δ ≥ −0.03 | pass (−0.014) |
| val_remix Δ ≥ −0.02 | pass (−0.005) |
| probe flat | pass (range 0) |
| **decision** | **promoted**: r2-prep via promote/r2-v8p2zw80 (e2e and export: docs/submissions.md on r2-prep) |

The pooled gen-test gain equals z6a's (+0.233), and the blend gives back most of z6a's challenge-distribution loss:
validation −0.035 → −0.014, val_remix −0.027 → −0.005 and G_low −0.028 → −0.005.

## Sixth batch 2026-11-29: gru_v8p2z7 (control) / gru_v8p2z7w (widened H 384). Colab prep
Question: does capacity help now that the training data is ~25x larger? z4w (z3d widened to H 384, challenge data only)
did not generalise better than z3e; with ext_mix the H 256 model may now be capacity-limited. Both runs continue the
submission gru_v8p2zw80 with gru_v8p2z6a's recipe unchanged (ext_mix, loss, lr 5e-5, selection = mean of validation /
gen_unseen_dev / gen_multi_dev, val every 2, patience 20 val points, 300 epochs, no EMA: it had no effect in z6b).

| config | init | model | seed |
|---|---|---|---|
| gru_v8p2z7 | weights/gru_v8p2zw80.pt | BiGRU H 256, 2,373,651 params | 9 |
| gru_v8p2z7w | weights/gru_v8p2zw80_w384.pt (zw80 widened) | BiGRU H 384, 5,033,363 params | 10 |

Widening (scripts/widen_gru.py --src weights/gru_v8p2zw80.pt --hidden 384 --seed 10, logs/widen_gru_v8p2zw80_w384.log;
the script gained --label, default the --out stem, for the checkpoint's config field): PASS. Equivalence on 20 stratified
validation files (rms_norm inference path) max |diff| 2.8e-7 (median 4.5e-8, tol 1e-5); 1,048,832 weights from new units all
0; step-1 grad on the outgoing new-unit weights 2.8e-4, incoming 1.7e-5 after one Adam step. 19.21 MiB.

CPU tests (logs/r2_z7_smoke.log; `train_dpesq.py --max-steps 1 --val-subset 3 --train-subset 3 --device cpu`): exit 0;
step-1 loss z7 0.6264, z7w 0.4489 (finite; different seeds draw different batches); 3.1 / 3.2 s per step; best.pt loads
with weights_only=True (9.07 / 19.21 MiB, model_cfg hidden 256 / 384). main.py with the 1-step best.pt on 20 validation
files: processed 20, failed 0, clipped 0; z7w (H 384) 4.8 / 5.2 s (~0.25 s per file, ~2 min for 483 files), H 256 4.2 s.

T4 estimate: z6a's log (same data and evaluation, 300 epochs, no early stop) = 27.4 s training per epoch + 65 s
evaluation every 2nd epoch = 5.0 h. Width did not change the T4 epoch time (z4w and z3e both 25.5 s median), so ~5.0 h
(z7) / ~5.1 h (z7w), one config per Colab account; Drive package nrc_ext_z6 unchanged. last.pt 27 / 58 MB.

### Results 2026-11-30: gru_v8p2z7w promoted, gru_v8p2z7 not
Weights (both load with `weights_only=True`, committed a531f94):
- z7 `034705ef8ab8a850b0bd4ddc981ebca991115b0fd561bc6632f7e02c1e7022d8` (9.07 MiB)
- z7w `4f6d483b330df1d0cccb33da4641299c3bcf04f1761280848d0f4167e61fc48a` (19.21 MiB)

Training (logs/train_log_v8p2z7{,w}.csv: epochs contiguous, step +81 on every row, no resume, 0 dropped / non-finite
PESQ rows). Epoch 0 = zw80 (eval.py rows): sel 3.0726, val 3.6393, G_unseen_dev 3.0173, G_multi_dev 2.5611.

| run | best epoch | stopped | sel | val | G_unseen_dev | G_multi_dev | train64 | gap |
|---|---|---|---|---|---|---|---|---|
| z7 (H 256) | 24 | 64 (early stop) | 3.0743 (+0.002) | 3.6176 (−0.022) | 3.0239 (+0.007) | 2.5814 (+0.020) | 3.9097 | 0.292 |
| z7w (H 384) | 148 | 188 (early stop) | 3.0993 (+0.027) | 3.6202 (−0.019) | 3.0660 (+0.049) | 2.6117 (+0.051) | 3.9276 | 0.308 |

z7 drops ~0.02 on validation at the first val point and its selection metric plateaus at once: at H 256 zw80 is already
at the ext_mix optimum. z7w keeps improving to epoch ~150 on the dev sets (+0.05), so the extra width is used.

Metrics: eval.py (`--jobs 1 --resume`, rms_norm), clean rows at a531f94. Paired analysis:
`python scripts/gen/r2_z7_paired.py test gru_v8p2z7 gru_v8p2z7w` > logs/r2_z7_paired.txt. 0 PESQ failures; gen_low hit the
known native pesq crash once per model and finished with `--resume` on the second try.

| set | zw80 | z7 | Δ z7 ± SE (z) | z7w | Δ z7w ± SE (z) |
|---|---|---|---|---|---|
| validation | 3.6393 / 1.06 | 3.6176 / 0.93 | −0.0217 ± 0.0057 (−3.8) | 3.6202 / 1.04 | −0.0191 ± 0.0043 (−4.5) |
| val_remix | 3.4907 / 1.01 | 3.4741 / 0.89 | −0.0167 ± 0.0034 (−4.9) | 3.4820 / 1.01 | −0.0087 ± 0.0043 (−2.0) |
| G_unseen_test (328) | 3.1729 / 0.90 | 3.1729 / 0.74 | +0.0000 ± 0.0056 (0.0) | 3.2169 / 0.92 | +0.0439 ± 0.0065 (+6.8) |
| G_multi_test (164) | 2.7413 / 0.71 | 2.7522 / 0.67 | +0.0109 ± 0.0059 (+1.8) | 2.7833 / 0.74 | +0.0421 ± 0.0083 (+5.1) |
| G_low (328) | 2.3062 / 0.32 | 2.2991 / 0.31 | −0.0071 ± 0.0043 (−1.6) | 2.2949 / 0.35 | −0.0114 ± 0.0060 (−1.9) |
| **pooled gen test (820)** | | | **−0.0007 ± 0.0031 (−0.2)** | | **+0.0214 ± 0.0040 (+5.4)** |
| probe −30/−20/−10/0 dB | 3.6393 × 4 | 3.6176 × 4 (range 0) | | 3.6202 × 4 (range 0) | |
| eval enhance s/file (CPU) | – | 0.12 | | 0.14 | |

Per corpus (Δ vs zw80):
| set | corpus | zw80 | Δ z7 | Δ z7w |
|---|---|---|---|---|
| G_unseen_test | DEMAND | 3.562 | −0.019 (z −2.6) | +0.013 (z 1.7) |
| G_unseen_test | ESC-50 | 2.859 | +0.029 (z 2.7) | +0.066 (z 5.4) |
| G_unseen_test | MUSAN | 3.095 | −0.010 (z −0.9) | +0.053 (z 4.3) |
| G_multi_test | D+E | 2.786 | −0.002 (z −0.2) | +0.048 (z 3.7) |
| G_multi_test | D+M | 3.043 | +0.007 (z 1.0) | +0.025 (z 1.6) |
| G_multi_test | E+M | 2.389 | +0.028 (z 2.7) | +0.053 (z 3.6) |

Per SNR (z7w): G_unseen +0.063 / +0.045 / +0.025 / +0.043 at −5 / 0 / 5 / 10 dB (all z ≥ 2.8); validation −0.012 /
−0.020 / −0.010 / −0.030 at 0 / 5 / 10 / 15 dB; val_remix −0.002 / −0.019 / −0.003 / −0.013; G_low −0.012 / −0.011 at
−10 / −5 dB. The cost on the challenge noise is spread over levels, largest at 15 dB on validation.

#### Rule (CLAUDE.md round 2, vs gru_v8p2zw80)
| criterion | z7 | z7w |
|---|---|---|
| primary: pooled gen Δ > 0, z ≥ 2 | **fail** (−0.001, z −0.2) | pass (+0.021, z 5.4) |
| validation Δ ≥ −0.03 | pass (−0.022) | pass (−0.019) |
| val_remix Δ ≥ −0.02 | pass (−0.017) | pass (−0.009) |
| probe flat | pass (range 0) | pass (range 0) |
| **decision** | not promoted | **promoted** |

WiSE-FT (task rule: only for a model that passes the primary but fails a secondary condition): not applicable. z7 fails
the primary and z7w passes all four, so no blend was made. Only passing candidate: z7w → r2-prep via promote/r2-v8p2z7w
(e2e and export: docs/submissions.md on r2-prep). r2-prep needs only GRUMask.MAX_PARAMS 5M → 6M (H 384 = 5,033,363
params); the width is read from the checkpoint's model_cfg.

## Seventh batch 2026-11-30: gru_v8p2z8w (H 512) / gru_v8p2z8c (more challenge noise, lower SNR). Colab prep
Both continue the candidate gru_v8p2z7w (val 3.620, val_remix 3.482, G_unseen_test 3.217, G_multi_test 2.783, G_low 2.295)
with its recipe (loss, fresh Adam lr 5e-5, selection = mean of validation / gen_unseen_dev / gen_multi_dev, val every 2,
patience 20 points, 300 epochs, no EMA). Width helped only once external data was added (z4w failed, z7w passed, z7
control flat), so z8w tests one more width step; z8c tests whether more challenge noise and harder SNRs recover the
validation / G_low cost (cumulative vs z3e: val -0.033, val_remix -0.014, G_low -0.016). New CLAUDE.md cumulative floor vs
gru_v8p2z3e: validation >= 3.60 and val_remix >= 3.46, in addition to the per-step bounds.
- **gru_v8p2z8w** (seed 11): init weights/gru_v8p2z7w_w512.pt, same ext_mix as z7w.
- **gru_v8p2z8c** (seed 12): init weights/gru_v8p2z7w.pt (H 384); ext_mix p_ext_noise 0.4 (challenge-noise share 0.6),
  SNR U[-15, 15] dB (z7w: 0.6, U[-10, 20]).

Widening (logs/widen_gru_v8p2z7w_w512.log; `widen_gru.py --src weights/gru_v8p2z7w.pt --hidden 512 --seed 11 --out
weights/gru_v8p2z7w_w512.pt --label gru_v8p2z7w_w512`): PASS. Equivalence on 20 stratified validation files max |diff|
2.46e-7 (median 4.5e-8, tol 1e-5); 1,540,352 weights from new units all 0; gradient check PASS. 8,676,115 params, 33.11 MiB
(< 50 MB), SHA-256 `e7c7ed2230d65119f742a78d29b2c20dc245832bc4f313cedf374eb9bc2be814`. GRUMask.MAX_PARAMS 6M -> 9M (only code change).

CPU tests (logs/r2_z8_smoke.log; `train_dpesq.py --max-steps 1 --val-subset 3 --train-subset 3 --device cpu`): exit 0;
step-1 loss z8w 0.5295, z8c 0.5240 (finite); loader prints p_ext_noise 0.6 / SNR (-10, 20) for z8w and 0.4 / (-15, 15) for
z8c; best.pt loads with weights_only=True (33.11 / 19.21 MiB, model_cfg hidden 512 / 384). main.py with the 1-step z8w
best.pt (H 512 from the config) on 20 validation files (logs/r2_z8w_main_cpu.log): processed 20, failed 0, clipped 0;
20.4-21.6 s, vs z7w 21.3 s in the same session (~1.0 s per file on today's loaded machine; z7w measured 0.25 s per file
on 2026-11-29), so H 512 adds no measurable CPU time at this scale; 483 files < 9 min worst case.

T4 estimate: z7w's log 30.0 s training per epoch (z7 H 256 27.2 s) + 67 s evaluation every 2nd epoch. Epoch time = a + b H^2
fitted to z7 / z7w gives ~33.9 s at H 512: ~5.7 h (z8w), ~5.3 h (z8c) for 300 epochs without early stop; one config per
Colab account, Drive package nrc_ext_z6 unchanged. last.pt ~100 / 58 MB.

### Results 2026-11-30: gru_v8p2z8w promoted, gru_v8p2z8c not
Weights (both load with `weights_only=True`, committed 3ac16b9):
- z8w `73d941ba0a2a20e6fdac024c0229f6c25c7a55fddf48774ee9039d9567ee95d8` (33.11 MiB, H 512, 8,676,115 params)
- z8c `0943f5032edbcd2d2f5031f90c4eceda147c542a80337b383870c170bba5161e` (19.21 MiB, H 384, 5,033,363 params)

Training (logs/train_log_v8p2z8{w,c}.csv: epochs contiguous, step +81 on every row, no resume, 0 dropped / non-finite
PESQ rows). Epoch 0 = z7w (training validator): sel 3.0993, val 3.6202, G_unseen_dev 3.0660, G_multi_dev 2.6117.

| run | best epoch | stopped | sel | val | G_unseen_dev | G_multi_dev | train64 | gap |
|---|---|---|---|---|---|---|---|---|
| z8w (H 512) | 72 | 112 (early stop) | 3.1202 (+0.021) | 3.6309 (+0.011) | 3.0929 (+0.027) | 2.6368 (+0.025) | 3.9056 | 0.275 |
| z8c (H 384, more challenge noise) | 6 | 46 (early stop) | 3.0970 (−0.002) | 3.6178 (−0.002) | 3.0579 (−0.008) | 2.6152 (+0.004) | 3.9024 | 0.285 |

z8w improves on all three selection parts by epoch ~50 and plateaus after 72. z8c's selection metric never beat its
init: its best is epoch 6, below epoch 0, and validation drifts to ~3.59 by epoch 40. So more challenge noise and
harder SNRs did not recover validation and cost generalisation.

Metrics: eval.py (`--jobs 1 --resume`, rms_norm), clean rows at 3ac16b9 (driver logs/r2_z8/run.sh, not committed). Paired
analysis: `python scripts/gen/r2_z8_paired.py test gru_v8p2z8w gru_v8p2z8c` > logs/r2_z8_paired.txt. 0 PESQ failures; every
eval finished on its first try (no gen_low crash this time).

| set | z7w | z8w | Δ z8w ± SE (z) | z8c | Δ z8c ± SE (z) |
|---|---|---|---|---|---|
| validation | 3.6202 / 1.04 | 3.6309 / 0.94 | +0.0107 ± 0.0052 (+2.1) | 3.6178 / 0.98 | −0.0024 ± 0.0044 (−0.5) |
| val_remix | 3.4820 / 1.01 | 3.4902 / 0.92 | +0.0082 ± 0.0041 (+2.0) | 3.4801 / 0.92 | −0.0019 ± 0.0038 (−0.5) |
| G_unseen_test (328) | 3.2169 / 0.92 | 3.2225 / 0.82 | +0.0056 ± 0.0046 (+1.2) | 3.2013 / 0.79 | −0.0156 ± 0.0058 (−2.7) |
| G_multi_test (164) | 2.7833 / 0.74 | 2.8085 / 0.68 | +0.0252 ± 0.0066 (+3.8) | 2.7762 / 0.63 | −0.0072 ± 0.0066 (−1.1) |
| G_low (328) | 2.2949 / 0.35 | 2.3017 / 0.28 | +0.0069 ± 0.0058 (+1.2) | 2.2864 / 0.28 | −0.0084 ± 0.0063 (−1.3) |
| **pooled gen test (820)** | | | **+0.0100 ± 0.0033 (+3.1)** | | **−0.0110 ± 0.0037 (−3.0)** |
| probe −30/−20/−10/0 dB | 3.6202 × 4 | 3.6309 × 4 (range 0) | | 3.6178 × 4 (range 0) | |
| main.py CPU, 164 val files | 27.7 / 28.4 s | 34.1 / 35.1 s | | (H 384 = z7w) | |

CPU: z7w and z8w alternated in one session (logs/cpu_time_r2_v8p2z8w.log); the first pair ran under load and is excluded. The
eval.py enhance_s column (z8w 0.75–0.83 s/file, z8c 0.21–0.25) reflects machine load during each run, not model size.

Per corpus (Δ vs z7w):
| set | corpus | z7w | Δ z8w | Δ z8c |
|---|---|---|---|---|
| G_unseen_test | DEMAND | 3.575 | −0.002 (z −0.4) | −0.011 (z −1.6) |
| G_unseen_test | ESC-50 | 2.925 | +0.005 (z 0.6) | −0.012 (z −1.3) |
| G_unseen_test | MUSAN | 3.148 | +0.015 (z 1.6) | −0.023 (z −1.8) |
| G_multi_test | D+E | 2.834 | +0.012 (z 1.3) | −0.017 (z −1.6) |
| G_multi_test | D+M | 3.068 | +0.031 (z 2.5) | −0.015 (z −1.3) |
| G_multi_test | E+M | 2.442 | +0.032 (z 2.7) | +0.010 (z 0.8) |

Per SNR (z8w): validation +0.027 / +0.018 / −0.002 / +0.013 at 0 / 5 / 10 / 15 dB; val_remix +0.008 / +0.019 / −0.009 /
+0.016; G_unseen +0.004 / +0.011 / −0.001 / +0.008 at −5 / 0 / 5 / 10 dB; G_low +0.009 / +0.004 at −10 / −5 dB. Unlike
z7w, z8w gains on the challenge distribution as well as on unseen noise; the largest gain is on two-noise mixtures.

#### Rule (CLAUDE.md round 2, vs gru_v8p2z7w, plus the cumulative floor vs gru_v8p2z3e)
| criterion | z8w | z8c |
|---|---|---|
| primary: pooled gen Δ > 0, z ≥ 2 | pass (+0.010, z 3.1) | **fail** (−0.011, z −3.0) |
| validation Δ ≥ −0.03 | pass (+0.011) | pass (−0.002) |
| val_remix Δ ≥ −0.02 | pass (+0.008) | pass (−0.002) |
| probe flat | pass (range 0) | pass (range 0) |
| floor: validation ≥ 3.60 | pass (3.6309) | pass (3.6178) |
| floor: val_remix ≥ 3.46 | pass (3.4902) | pass (3.4801) |
| **decision** | **promoted** | not promoted |

WiSE-FT (only for a model that passes the primary but fails a secondary condition or the floor): not applicable. z8c fails
the primary and z8w passes every condition, so no blend was made. Only passing candidate: z8w → r2-prep via
promote/r2-v8p2z8w (7ccde09, 841140e; merge c3cf26e, tag r2-ready moved). Only code change: GRUMask.MAX_PARAMS 6M → 9M.
selfcheck OK; e2e PASSED at 7ccde09 (ROUND 2, torch 2.15.0+cpu fresh venv, torch_pesq / torchaudio not importable,
checklist 1-8 PASS; main.py validation 3.6309 / 0.94 dB = eval.py). Submission repo export 434f590 (local + GitHub
e2e --repo-url PASS, bit-identical on 164 files; docs/submissions.md on r2-prep). No submission tag.

## Eighth batch 2026-11-30: gru_v8p2z9a (polar phase mask) / gru_v8p2z9b (phase + magnitude up to 1.5). Colab prep
Both continue the candidate gru_v8p2z8w (val 3.631, val_remix 3.490, G_unseen_test 3.223, G_multi_test 2.809, G_low 2.302)
with its recipe (ext_mix, 0.2 cmag + 0.32 torch-pesq, fresh Adam lr 5e-5, selection = mean of validation / gen_unseen_dev /
gen_multi_dev, val every 2, patience 20 points, 300 epochs, no EMA, init weights/gru_v8p2z8w.pt). Motivation: width gains
are now small (z8w +0.010 pooled), the clean-phase oracle on v5b gave +0.29 validation, and a 0-1 magnitude mask cannot
restore masked speech or correct phase; v7a (CRM from scratch with an SNR-type loss) failed, so this is a
function-preserving warm start instead.
- Model (`src/nrc/models/gru_mask.py`, `mask_type: polar`): M = m * g * exp(j phi) applied to the noisy complex STFT, ISTFT
  as before; m = the existing sigmoid mask, phi = pi * tanh(out_phase(h)), g = 1 + 0.5 * tanh(out_gain(h)) when
  `polar_gain: true` (else g = 1). out_phase / out_gain = Linear(2H->F), weight and bias zero-initialised, created after
  all existing modules. `load_partial` loads a "mag" checkpoint and leaves the heads at zero. Defaults off: only
  non-default options enter model_cfg, so every existing checkpoint / config is unchanged (z8w bit-identical, below).
  GRUMask.MAX_PARAMS 9M -> 10M.
- Training (`scripts/train_mgan.py:g_regression`, `scripts/train_dpesq.py`): polar models allowed; cmag is computed on
  |enhanced| = m g |X| (consistent with the complex output; phi gets gradient only through the waveform / PESQ term);
  magnitude-mask path unchanged. init_from is loaded with load_partial (strict except the new zero-init heads).
- **gru_v8p2z9a** (seed 13): phase head only. 8,939,540 params, 34.11 MiB.
- **gru_v8p2z9b** (seed 14): phase + magnitude heads. 9,202,965 params, 35.12 MiB.

Function check (`scripts/r2_polar_check.py`, logs/r2_polar_check.log): PASS. On 20 stratified validation files (seed 0)
through nrc.methods.gru_mask.enhance (rms_norm): z8w with the new code vs the pre-change code max |diff| 0; z9a and z9b at
init (heads zero, from z8w via load_partial, saved / reloaded with weights_only=True) vs z8w max |diff| 0 (tol 1e-6).
One training step (dpesq_loss, config weights, 4 validation pairs): gradient norms out_phase.weight 0.491 / bias 0.028,
out_gain.weight 0.253 / bias 0.015 (finite, non-zero); after one Adam step every head parameter moved (max 5e-5).

CPU tests (logs/r2_z9{a,b}_smoke.log; `train_dpesq.py --max-steps 1 --val-subset 3 --train-subset 3 --device cpu`):
exit 0, finite losses (z9a 0.436, z9b 0.416), heads reported at zero init, best.pt loads with weights_only=True and
load_weights (model_cfg mask_type polar [+ polar_gain]). main.py with each 1-step best.pt (config with params.weights
pointed at it) on 20 validation files (logs/r2_z9{a,b}_main_cpu.log): processed 20, failed 0, clipped 0; names, sample
rate, channels, frame count and subtype equal to the inputs; max peak 0.26; 6.1 / 5.8 s for 20 files (~0.3 s per file),
z8w 5.9 s in the same session, so the heads add no measurable CPU time.

T4 estimate: z8w's log 35.1 s training per epoch (mean) + 65 s evaluation every 2nd epoch; the heads add one or two
Linear(1024->257) layers and elementwise complex ops, so ~5.7 h per config for 300 epochs without early stop (z8w stopped
at epoch 112 = 2.1 h). One config per Colab account (notebooks/colab_train.ipynb CONFIGS [gru_v8p2z9a, gru_v8p2z9b]);
Drive package nrc_ext_z6 unchanged; last.pt ~107 / ~110 MB.

### Results 2026-12-01: gru_v8p2z9b promoted, gru_v8p2z9a passes but is dominated
Weights (both load with `weights_only=True`, committed 428c67f):
- z9a `575393f82e6fb7fa7fda7ca50ec5f3861f18f5c1c8d81f0a10f0a70049769eca` (34.11 MiB, polar phase head, 8,939,540 params)
- z9b `51ac5fb38d370e793fdab8054a8108743c7e22a2f1659cebf4f70dc850ca2f2c` (35.12 MiB, phase + gain heads, 9,202,965 params)

Training (logs/train_log_v8p2z9{a,b}.csv: epochs contiguous, step +81 on every row, 0 dropped / non-finite PESQ rows,
~35.5 s per training epoch on T4). Epoch 0 = z8w: sel 3.1202, val 3.6309, G_unseen_dev 3.0929, G_multi_dev 2.6368.

| run | best epoch | stopped | sel | val | G_unseen_dev | G_multi_dev | train64 | gap |
|---|---|---|---|---|---|---|---|---|
| z9a (phase) | 40 | 80 (early stop) | 3.1424 (+0.022) | 3.6510 (+0.020) | 3.1080 (+0.015) | 2.6681 (+0.031) | 3.8958 | 0.245 |
| z9b (phase + gain) | 106 | 146 (early stop) | 3.1688 (+0.049) | 3.6819 (+0.051) | 3.1337 (+0.041) | 2.6907 (+0.054) | 3.9037 | 0.222 |

The train-validation gap shrinks (z8w 0.275 → 0.245 / 0.222): the new heads help on held-out data, not only on train.

Metrics: eval.py (`--jobs 1 --resume`, rms_norm), rows at 428c67f (driver logs/r2_z9/run.sh, not committed). One native
pesq segfault on z9a gen_low (resumed from 86 rows, second try ok); the z9b -30 dB probe was interrupted by a memory
shortage (PID 15680) and resumed from 76 rows. The z9b gen_low row was written with hash `unknown` (eval.py's
`git rev-parse` call failed during the memory shortage); HEAD was 428c67f from 09:49 throughout (reflog) and the tracked
tree was clean apart from results/experiments.csv, so the hash was corrected by hand to 428c67f (metrics unchanged;
eval_gen_low.csv has 328 unique rows, 0 PESQ failures). Paired analysis:
`python scripts/gen/r2_z9_paired.py test gru_v8p2z9a gru_v8p2z9b` > logs/r2_z9_paired.txt.

| set | z8w | z9a | Δ z9a ± SE (z) | z9b | Δ z9b ± SE (z) |
|---|---|---|---|---|---|
| validation | 3.6309 / 0.94 | 3.6510 / 0.71 | +0.0201 ± 0.0047 (+4.3) | 3.6819 / 0.55 | +0.0511 ± 0.0063 (+8.1) |
| val_remix | 3.4902 / 0.92 | 3.5046 / 0.68 | +0.0144 ± 0.0038 (+3.8) | 3.5346 / 0.48 | +0.0444 ± 0.0059 (+7.5) |
| G_unseen_test (328) | 3.2225 / 0.82 | 3.2398 / 0.63 | +0.0174 ± 0.0053 (+3.3) | 3.2660 / 0.46 | +0.0435 ± 0.0081 (+5.3) |
| G_multi_test (164) | 2.8085 / 0.68 | 2.8140 / 0.42 | +0.0055 ± 0.0084 (+0.6) | 2.8542 / 0.30 | +0.0457 ± 0.0109 (+4.2) |
| G_low (328) | 2.3017 / 0.28 | 2.3065 / 0.21 | +0.0048 ± 0.0082 (+0.6) | 2.3085 / 0.19 | +0.0068 ± 0.0101 (+0.7) |
| **pooled gen test (820)** | | | **+0.0100 ± 0.0042 (+2.35)** | | **+0.0292 ± 0.0057 (+5.17)** |
| probe −30/−20/−10/0 dB | 3.6309 × 4 | 3.6510 × 4 (range 0) | | 3.6819 × 4 (range 0) | |
| main.py CPU, 164 val files | 96.0 / 96.9 s | | | 99.0 / 103.9 s | |

CPU (logs/cpu_time_r2_v8p2z9b.log): z8w and z9b alternated in one session, first pair = warm-up. The laptop ran on
battery, so absolute times are ~3x the 2026-11-30 AC session (z8w 34-35 s); within the session z9b is ~5 % slower
than z8w (both far below 180 s).

Per corpus (Δ vs z8w): G_unseen_test DEMAND +0.010 (z 1.7) / +0.053 (z 4.8), ESC-50 +0.023 (z 2.2) / +0.041 (z 2.7),
MUSAN +0.019 (z 1.9) / +0.036 (z 2.3) for z9a / z9b; G_multi_test D+E +0.031 (z 2.7) / +0.074 (z 5.3), D+M −0.012
(z −0.6) / +0.021 (z 0.9), E+M −0.003 (z −0.2) / +0.042 (z 2.4).
Per SNR (z9b): validation +0.092 / +0.056 / +0.050 / +0.038 at 0 / 5 / 10 / 15 dB; val_remix +0.033 / +0.049 / +0.058 /
+0.037; G_unseen +0.025 / +0.051 / +0.068 / +0.030 at −5 / 0 / 5 / 10 dB; G_low −0.003 (z −0.2) / +0.016 (z 1.3) at
−10 / −5 dB. The gain is broad except at −10 dB, where neither model improves on z8w.
SNR (auxiliary) drops with the phase head: validation 0.94 → 0.71 (z9a) / 0.55 dB (z9b), G sets similarly. Under
rms_norm the output level is fixed, so SNR here mostly tracks waveform alignment with the clean reference; it is not a
ranking criterion and PESQ rises on every set.

Mask usage (`python scripts/gen/r2_z9_mask_stats.py gru_v8p2z9a gru_v8p2z9b` > logs/r2_z9_mask_stats.txt; all STFT
bins, inference input path):
| model | split | mean abs phi | bins abs phi > 10° | same, m > 0.5 bins | bins m g > 1 | mean m g there |
|---|---|---|---|---|---|---|
| z9a | validation | 25.5° | 70.0 % | 63.8 % | – | – |
| z9a | gen_low | 27.0° | 72.0 % | 60.9 % | – | – |
| z9b | validation | 40.0° | 83.9 % | 75.7 % | 0.67 % | 1.18 |
| z9b | gen_low | 43.8° | 85.6 % | 72.8 % | 0.30 % | 1.18 |
Both models use the phase head heavily, including on speech-dominated bins (not only on near-zero-mask bins where phase
does not matter). z9b's gain head rarely exceeds 1 (< 1 % of bins, ~1.18x there); its main effect is through g < 1
together with a stronger phase correction, i.e. the gain head lets the magnitude and phase parts specialise.

#### Rule (CLAUDE.md round 2, vs gru_v8p2z8w, plus the cumulative floor vs gru_v8p2z3e)
| criterion | z9a | z9b |
|---|---|---|
| primary: pooled gen Δ > 0, z ≥ 2 | pass (+0.010, z 2.35) | pass (+0.029, z 5.17) |
| validation Δ ≥ −0.03 | pass (+0.020) | pass (+0.051) |
| val_remix Δ ≥ −0.02 | pass (+0.014) | pass (+0.044) |
| probe flat | pass (range 0) | pass (range 0) |
| floor: validation ≥ 3.60 | pass (3.6510) | pass (3.6819) |
| floor: val_remix ≥ 3.46 | pass (3.5046) | pass (3.5346) |
| **decision** | passes, not chosen | **promoted** |

WiSE-FT (only for a model that passes the primary but fails a secondary condition or the floor): not applicable, both
pass every condition. Between the two passing models z9b is chosen: larger pooled gen delta (+0.029 vs +0.010) and higher
on every set; validation and val_remix were not used for the choice beyond the rule thresholds.

## Open issue 2026-12-01: can the native pesq crash hit the candidate's outputs? No (0 / 2460)
Question: would the intermittent pesq 0.0.4 segfault (Windows 0xC0000005; docs/r2_gen_suite.md, so far seen only on the
*noisy* reference score of one G_low utterance) occur when the TA scores our gru_v8p2z9b + rms_norm outputs? A PESQ
error on a hidden-test file would withhold the round-2 score.

Setup: z9b outputs written as 16-bit PCM exactly as main.py writes them (`scripts/enhance.py --config
configs/dl/gru_v8p2z9b.yaml`; validation 164 + G_low 328 = 492 files, 0 clipped samples). Note: enhance.py does not
resolve derived splits through `split_root`, so G_low was run with `--data-root data/gen/gen_low` (no code change).
Every file was scored as `pesq(16000, clean, enhanced, 'wb')` in its own fresh process (`python -I`, env nrc,
Python 3.12.16, pesq 0.0.4), 5 passes over all 492 files = 2460 calls. Exit code, stdout/exception and stderr were
recorded per call, and free physical / commit memory after every failed call and at the end of each pass.
Scripts and raw data: logs/r2_pesq_crash/ (pesq_one.py worker, pesq_scan.py driver, pesq_analyze.py, scan.csv,
scan.log, summary.txt, enhance.log).

| check | result |
|---|---|
| native crashes (exit != 0, incl. 0xC0000005) | **0 / 2460** (0 in each of the 5 passes) |
| Python exceptions from pesq | 0 |
| files whose score differs across the 5 passes | **0 / 492** (all bit-identical) |
| scan score vs eval.py row (outputs/gru_v8p2z9b/eval_*.csv) | identical on 492 / 492 (max abs diff 0) |
| means | validation 3.6819, G_low 2.3085 (= the promotion rows) |
| free memory at pass ends (physical / commit) | 3.6–4.5 GB / 5.9–6.3 GB of 16 GB |

Because no call crashed, tasks 2 (trigger + harmless output change) and 3 (random flake) do not apply; there was no
crash at which to log memory. The earlier crash signature was a score that changed between runs on the same input
(uninitialised read in pesq). Every z9b output is deterministic, including the −10 / −5 dB G_low files with the
crash-prone wind utterance (`speaker015_utt01_seg0013_gl0/gl1`). This matches the 2026-11-26 scan of z3e.
**Conclusion: hidden-test risk from our outputs stays low; no main.py change and no mitigation needed.**
Residual risk: the hidden test has noise types we have not seen. The trigger needs an output that is mostly broadband
noise over the full 3 s, and z9b removes most of that noise. The noisy-reference crash in our own eval.py (`pesq_in`)
is a tooling issue only; `--resume` handles it.

## Ninth batch 2026-12-02: broader external noise (nrc_ext_z10), G_unseen2, gru_v8p2z10a / gru_v8p2z10b. Colab prep
**Why.** The hidden test uses only noise we have never seen, and its score follows G_unseen_test (docs/leaderboard.md).
The external pool so far (DEMAND / ESC-50 / MUSAN, about 6 h after trimming) has almost no babble, cafe or restaurant noise
and little traffic or machinery noise. Three public corpora were added. Details, licences and hashes are in
docs/external_data.md.

| corpus | licence | kept (pre-split) | split unit | train_pool / gen_dev / gen_test |
|---|---|---|---|---|
| WHAM! noise (subset, ch 0) | CC BY-NC 4.0 | 6,860 / 20.0 h | official tr / cv / tt (location-disjoint; the subset keeps all 188 / 37 / 24 recordings and 25 / 11 / 8 locations) | 4,842 / 684 / 1,334 (14.0 / 2.0 / 4.0 h) |
| UrbanSound8K (no street_music) | CC BY-NC 4.0 per the Zenodo record metadata (some catalogs list CC BY-NC 3.0; verify) | 7,732 / 7.6 h | freesound fsID | 4,874 / 783 / 1,197 (4.9 / 0.8 / 1.2 h) |
| FSD50K eval (no voice / music labels) | CC BY 4.0 (dataset); per clip CC0 3,398 / BY 2,127 / BY-NC 938 / Sampling+ 266 | 6,729 / 19.4 h | freesound uploader | 4,601 / 489 / 1,209 (13.3 / 1.5 / 3.3 h) |

- **Overlap check** (`scripts/gen/check_overlap_new.py`; logs/gen_overlap_new.txt, splits/gen/overlap_matches_new.csv):
  - Index: 24,268 files (all old corpus files, including gen_dev / gen_test, plus all new files).
  - Challenge noise vs new files: **0 matches** (lowest BER 0.450).
  - WHAM!: 0 matches.
  - New-file windows: 1,192 of 49,901 matched.
  - Freesound-id collisions: 937 rows (US8K / FSD50K vs ESC-50 and each other).
  - Excluded: only the new members, **1,308 files** (US8K 878, FSD50K 430), listed in splits/gen/excluded_new.txt.
    The 9 old split lists and the 5 old gen sets are byte-identical (sha256).
  - Positive control: 30/40.
- **Deviation from the plan.** FSD50K was not capped at 15 h. The z10 noise budget (≤ 4 GB) holds with all of it:
  the new noise_pool is 3.47 GB.
- **G_unseen2_test / G_unseen2_dev** (`make_gen_sets.py --sets gen_unseen2_dev gen_unseen2_test`):
  - 328 files each: validation clean + one new-corpus noise, WHAM! / US8K / FSD50K 110 / 109 / 109, SNR −5 / 0 / 5 / 10 dB with 82 each.
  - Seeds: test 2027, dev 2028.
  - Max SNR error 0.0002 / 0.0008 dB; 91 / 89 peak-guarded (scaled jointly with their clean file).

### Baseline on G_unseen2_test (eval.py, clean 1e23763, rms_norm; logs/r2_z10_baseline.txt)
| model | PESQ / SNR (dB) | FSD50K | US8K | WHAM! | −5 dB | 0 dB | 5 dB | 10 dB |
|---|---|---|---|---|---|---|---|---|
| noisy input | 1.196 / 2.50 | 1.222 | 1.195 | 1.171 | 1.097 | 1.098 | 1.197 | 1.390 |
| gru_v8p2zw80 | 2.802 / 0.70 | 2.878 | 2.890 | 2.640 | 2.061 | 2.590 | 3.077 | 3.480 |
| **gru_v8p2z9b** | **2.898** / 0.31 | 3.007 | 2.966 | 2.723 | 2.145 | 2.672 | 3.200 | 3.574 |

Paired z9b − zw80: **+0.096 ± 0.018 (z 10.8)**; FSD50K +0.129, US8K +0.076, WHAM! +0.084.
- G_unseen2_test is harder than G_unseen_test (zw80 2.80 vs 3.17; the hidden score 3.09 lies between them).
- WHAM! (cafe / restaurant / bar babble) is the weakest corpus for both models.
- z9b's gain over zw80 is about twice its G_unseen_test gain, so the new set separates models well.

### Package nrc_ext_z10 (`build_ext_package.py --name nrc_ext_z10 --corpora all --dev-sets gen_unseen_dev gen_multi_dev gen_unseen2_dev --libri-from data_ext/pkg/nrc_ext_z6`)
- `librispeech/` is copied from z6 and is byte-identical (hash-checked against z6's MANIFEST): 2.602 GB.
- `noise_pool/`, 4.174 GB:
  - 16,219 files: DEMAND 12, ESC-50 1,355, MUSAN 620, WHAM! 4,842 (14.0 h), US8K 4,844 (4.8 h), FSD50K 4,546 (11.3 h).
  - Status: 14,019 kept, 2,200 trimmed, 98 silent and dropped.
  - The 1,987 old rows are sample-identical to z6.
- `gen/`: gen_unseen_dev, gen_multi_dev and gen_unseen2_dev, 0.158 GB.
- **Total 6.934 GB (6.458 GiB), 1,672 files.** `--verify` found 0 bad files.
- Upload the local folder `data_ext/pkg/nrc_ext_z10` to `MyDrive/nrc_ext_z10` on both Colab accounts. `MyDrive/nrc_ext_z6` can then be deleted.

### Configs and tests
- `gru_v8p2z10a` (external share 0.6 = 0.1 per corpus, seed 15) and `gru_v8p2z10b` (0.8, seed 16):
  - Init from `weights/gru_v8p2z9b.pt`; all keys load, fresh Adam.
  - `ext_mix.corpora` lists the 6 corpora and is asserted against the package.
  - Selection = mean of validation, gen_unseen_dev, gen_multi_dev and gen_unseen2_dev. The log gains a `gu2_dev_pesq` column.
  - Everything else equals z9b.
- CPU tests (logs/r2_z10_smoke.log; `train_dpesq.py --max-steps 1 --val-subset 3 --train-subset 3 --device cpu`):
  - Both exit 0, and the ext pool lists the 6 corpora.
  - The 1-step best.pt (35.12 MiB) loads with weights_only=True.
- Leak test (`scripts/gen/z10_leak_test.py`; logs/r2_z10/leak_test.log):
  - The real z10 package loads.
  - Any gen_dev, gen_test or excluded rel of each of the 6 corpora is refused, and train_pool rels load: 20 / 20 cases OK.
  - tests/test_ext_mix.py still passes, and the z6 package still loads.
- Notebook: package nrc_ext_z10, three selection sets copied. Account A sets `CONFIGS = ['configs/dl/gru_v8p2z10a.yaml']`
  and account B sets `['configs/dl/gru_v8p2z10b.yaml']`. About 6 h each on a T4 if neither stops early.

### Results 2026-12-02: gru_v8p2z10a promoted, gru_v8p2z10b passes but is dominated
Rule revised before any z10 result was seen (CLAUDE.md, commit d20a33a): primary = pooled paired PESQ delta vs the
candidate over G_unseen_test + G_unseen2_test + G_multi_test (820 files) > 0 with z >= 2; secondary = validation
>= -0.03, val_remix >= -0.02, G_low >= -0.03, probe flat; cumulative floor vs z3e unchanged. G_low moved from the primary
pool to a secondary guard because the hidden set is all unseen noise at moderate SNR (docs/leaderboard.md calibration).

Weights (both load with `weights_only=True` and `load_weights`, committed b9310fe; 9,202,965 params, 35.12 MiB; promoted z10a = r2-prep 00b339b, submission repo 2056357):
- z10a `3fdc2f4721db3ee3015ed74ad37e8f121c0b1a6b9d4631a8abb4aaf99f889579`
- z10b `e0f2fdb0059a80a769168326f54191449e8fde8b3683970f35e16d9fca766158`

Training (logs/train_log_v8p2z10{a,b}.csv: epochs contiguous, step +81 per row, 0 dropped / non-finite PESQ rows,
37.0 / 38.1 s per training epoch on T4). Epoch 0 = z9b: validation 3.6819, G_unseen_dev 3.1337, G_multi_dev 2.6907,
G_unseen2_dev 2.8347 (eval.py at b9310fe), sel 3.0853.

| run | best epoch | stopped | sel | val | G_unseen_dev | G_multi_dev | G_unseen2_dev | train64 | gap |
|---|---|---|---|---|---|---|---|---|---|
| z10a (ext share 0.6) | 202 | 242 (early stop) | 3.1233 (+0.038) | 3.6920 (+0.010) | 3.1761 (+0.042) | 2.7403 (+0.050) | 2.8850 (+0.050) | 3.9295 | 0.238 |
| z10b (ext share 0.8) | 116 | 156 (early stop) | 3.1127 (+0.027) | 3.6773 (−0.005) | 3.1666 (+0.033) | 2.7171 (+0.026) | 2.8897 (+0.055) | 3.8819 | 0.205 |

z10a kept improving slowly until epoch 202, then 20 val points without a new best; z10b peaked at epoch 116. All
gains are on the three gen dev sets; validation is flat.

Metrics: eval.py (`--jobs 1 --resume`, rms_norm), rows at b9310fe (driver logs/r2_z10e/run.sh, not committed). The
known native pesq segfault (noisy reference, G_low) hit z10a gen_low once and z10b gen_low twice; resumed, every set
has 0 PESQ failures. Paired analysis: `python scripts/gen/r2_z10_paired.py test gru_v8p2z10a gru_v8p2z10b` >
logs/r2_z10_paired.txt.

| set | z9b | z10a | Δ z10a ± SE (z) | z10b | Δ z10b ± SE (z) |
|---|---|---|---|---|---|
| validation | 3.6819 / 0.55 | 3.6920 / −0.01 | +0.0101 ± 0.0055 (+1.8) | 3.6773 / 0.11 | −0.0046 ± 0.0051 (−0.9) |
| val_remix | 3.5346 / 0.48 | 3.5492 / −0.02 | +0.0146 ± 0.0062 (+2.3) | 3.5368 / 0.08 | +0.0022 ± 0.0056 (+0.4) |
| G_unseen_test (328) | 3.2660 / 0.46 | 3.3066 / −0.03 | +0.0406 ± 0.0065 (+6.2) | 3.3065 / 0.09 | +0.0405 ± 0.0067 (+6.0) |
| G_unseen2_test (328) | 2.8980 / 0.31 | 2.9493 / 0.05 | +0.0513 ± 0.0062 (+8.3) | 2.9421 / 0.14 | +0.0441 ± 0.0070 (+6.3) |
| G_multi_test (164) | 2.8542 / 0.30 | 2.8997 / 0.04 | +0.0454 ± 0.0094 (+4.9) | 2.8896 / 0.12 | +0.0353 ± 0.0091 (+3.9) |
| G_low (328) | 2.3085 / 0.19 | 2.3445 / 0.04 | +0.0360 ± 0.0106 (+3.4) | 2.3278 / 0.09 | +0.0193 ± 0.0096 (+2.0) |
| **pooled primary (820)** | 3.0364 | **3.0823** | **+0.0459 ± 0.0040 (+11.3)** | 3.0774 | **+0.0409 ± 0.0043 (+9.6)** |
| probe −30/−20/−10/0 dB | 3.6819 × 4 | 3.6920 × 4 (range 0) | | 3.6773 × 4 (range 0) | |
| main.py CPU, 164 val files (mean r2-r3) | 100.8 s | 96.5 s | | 91.8 s | |

CPU (logs/cpu_time_r2_v8p2z10.log): the three models alternated in one session on AC power, 3 rounds (r1 warm-up). The
machine was loaded (66-117 s for the same architecture, 9.20M params), so the models run at the same speed (~0.6 s per
file here, far below 180 s per 164 files).

Per corpus (Δ vs z9b, z10a / z10b): G_unseen2_test WHAM! 2.723 → 2.785 / 2.777 (+0.062 z 5.1 / +0.054 z 4.0), FSD50K
+0.051 (z 5.5) / +0.040 (z 3.8), US8K +0.041 (z 3.9) / +0.039 (z 3.1); G_unseen_test DEMAND +0.010 (z 1.2) / +0.028
(z 3.0), ESC-50 +0.064 (z 4.6) / +0.042 (z 3.0), MUSAN +0.048 (z 4.7) / +0.053 (z 4.6); G_multi_test D+E +0.026 /
+0.019, D+M +0.048 / +0.052, E+M +0.063 / +0.035.
Per SNR (z10a): G_unseen +0.057 / +0.035 / +0.028 / +0.043 at −5 / 0 / 5 / 10 dB; G_unseen2 +0.067 / +0.053 / +0.056 /
+0.030; G_low +0.048 (z 3.0) / +0.024 (z 1.7) at −10 / −5 dB (z9b had no gain at −10 dB over z8w); validation −0.009 /
+0.009 / +0.018 / +0.008 at 0 / 5 / 10 / 15 dB.
Reading: the broader noise pool helps on every unseen-noise set, including the old DEMAND / ESC-50 / MUSAN corpora it
already had (the new corpora add babble, traffic and machinery variety). WHAM! babble gains most but stays the weakest
corpus (2.785). The higher external share (z10b, 0.8) is not better: it loses ~0.01 on validation / val_remix and
~0.007-0.017 on G_unseen2 / G_multi / G_low; 0.6 keeps more challenge noise in the mix.
SNR (auxiliary) drops further (validation 0.55 → −0.01 dB for z10a); as for z9b this reflects alignment under
rms_norm, not noise level, and is not a ranking criterion.

#### Rule (CLAUDE.md round 2 revised 2026-12-02, vs gru_v8p2z9b, plus the cumulative floor vs gru_v8p2z3e)
| criterion | z10a | z10b |
|---|---|---|
| primary: pooled Δ (G_unseen + G_unseen2 + G_multi) > 0, z ≥ 2 | pass (+0.046, z 11.3) | pass (+0.041, z 9.6) |
| validation Δ ≥ −0.03 | pass (+0.010) | pass (−0.005) |
| val_remix Δ ≥ −0.02 | pass (+0.015) | pass (+0.002) |
| G_low Δ ≥ −0.03 | pass (+0.036) | pass (+0.019) |
| probe flat | pass (range 0) | pass (range 0) |
| floor: validation ≥ 3.60 / val_remix ≥ 3.46 | pass (3.6920 / 3.5492) | pass (3.6773 / 3.5368) |
| **decision** | **promoted** (highest pooled primary mean 3.0823) | passes, not chosen (3.0774) |

WiSE-FT: not applicable (it is only for a model that passes the primary but fails a secondary condition or the floor;
both pass everything).

## 2026-12-02 (later): CJY-noise-reduction review — v3 / stress eval, time-shift TTA (not promoted), report figures
Review of the teammate branch (CHOI JUNYEONG), what we adopt and what we skip: docs/cjy_review.md. Eval rows at clean
042731e (results/experiments.csv, notes "exp/r2-ext CJY review"); `--jobs 1 --resume`, one process at a time.

### Time-shift TTA on gru_v8p2z10a: fails the gate, closed
- Implementation: `params.tta_shifts` K in src/nrc/methods/gru_mask.py. K copies are delayed by round(k · 128 / K)
  samples, run in one batch, shifted back and averaged before the rms_norm peak cap. K = 1 is the default and is
  bit-identical to the code before the change (checked against HEAD on 20 validation files).
  Configs: configs/dl/gru_v8p2z10a_tta{2,4}.yaml.
- K pick on the dev sets (rule fixed beforehand: higher mean of the three; a tie within 0.0005 picks K = 2), from
  logs/r2_tta_dev.txt:

  | set | K = 2 | K = 4 |
  |---|---|---|
  | gen_unseen2_dev | 2.8900 | 2.8823 |
  | gen_unseen_dev | 3.1787 | 3.1815 |
  | gen_multi_dev | 2.7438 | 2.7484 |
  | mean | 2.9375 | 2.9374 |

  The means tie, so **K = 2**. Paired K4 − K2 on gen_unseen2_dev is −0.0077 (z −2.5).
- Gate: tta2 vs z10a, paired, stricter rule for an imported idea (primary z ≥ 2.5).

  | set | tta2 | z10a | Δ (z) |
  |---|---|---|---|
  | validation | 3.6962 | 3.6920 | +0.0042 (1.0) |
  | val_remix | 3.5575 | 3.5492 | +0.0082 (1.7) |
  | G_unseen_test | 3.3142 | 3.3066 | +0.0077 (2.8) |
  | G_unseen2_test | 2.9550 | 2.9493 | +0.0057 (1.8) |
  | G_multi_test | 2.8906 | 2.8997 | −0.0090 (−1.9) |
  | **pooled primary (820)** | | | **+0.0035 (z 1.81 < 2.5): FAIL** |

  The probe is flat: 3.6962 at −30 / −20 / −10 / 0 dB.
- G_low was stopped after 86 / 328 files: the background queue was killed for low memory, and the run was then dropped
  as moot. The CPU timing for 483 files was dropped too. In eval.py, enhancement takes 0.375 s per file with K = 2
  against about 0.2 s without TTA.
- **Decision:** not promoted. r2-prep, r2-ready, configs/submission.yaml and the submission repo are unchanged. The
  option stays in the exp/r2-ext code with default off.

### v3 (16 synthetic noise kinds) and stress set (7 types): information only, not used for gating
Sets: scripts/gen/make_v3_sets.py (port of the teammate's generator, attributed) and scripts/gen/make_stress_set.py,
built from the validation clean files. Full breakdown: logs/r2_v3_report.txt (`python scripts/gen/r2_v3_report.py
gru_v8p2z9b gru_v8p2z10a`).

Overall, z9b → z10a:

| set | z9b | z10a | paired Δ |
|---|---|---|---|
| v3_test (328) | 3.0063 | 3.0919 | +0.086 (z 5.5) |
| stress (280) | 2.9749 | 3.0166 | +0.042 (z 4.8) |

Every SNR band improves.

**Weakest v3 kinds for z10a:**

| kind | PESQ |
|---|---|
| babble | 2.53 |
| rain | 2.65 |
| AM pink | 2.76 |
| low band | 2.77 |
| speech-shaped | 2.78 |
| music-like | 2.85 (the only v3 kind with a negative Δ, −0.009) |

So the weak spots are **speech-like and modulated noise**.

**Tonal kinds are not z10a's weak spot:**

| kind | PESQ |
|---|---|
| hum | 3.05 |
| siren | 3.01 |
| beeps | 3.94 |

This differs from the teammate's e32 profile.

**z9b → z10a on v3:**
- Largest gain: violet noise, 2.88 → 3.70 (+0.82, z 5.3).
- Reverberant noise: 3.01, against 3.17 dry.
- At −10 dB: 1.93.

**Weakest stress types for z10a:**

| type | PESQ | Δ vs z9b |
|---|---|---|
| very low SNR (−15 / −10 dB) | 1.91 (−15 dB alone 1.70) | |
| two noises | 2.80 | |
| telephone band | 3.11 | −0.015, z −0.7 (the only stress regression) |

Notes:
- Quiet input (−45 dBFS) scores 3.37 for z10a, close to the other types: rms_norm keeps the model level-invariant.
- The course SNR of the quiet type is −12.6 dB because the output stays at the normalised level; that is the SNR
  metric's scale dependence, not a defect.

**Implication for exp/r2-aug:**
- gru_v8p2z11b (synthetic babble) targets the weakest kind directly.
- gru_v8p2z11a (synthetic noise + shape randomisation) targets coloured, modulated and band-limited noise.
- v3 is not a clean test for z11a.

### Report figures
docs/figures/r2_final/{babble,broadband,tonal,impulsive,low_snr}.png come from scripts/gen/r2_final_figures.py, which
takes the median-PESQ file per category. Each figure has a one-line note in docs/figures/r2_final/README.md.

The figures show a long-standing artefact: a steady 0.47–0.66 kHz line in the enhanced output, also in speech pauses.
- Level: −57 dBFS in a pause, against −36 dBFS for the file and −44.7 dBFS for the clean background.
- Present in every model checked, from z3e to z10a.
- It is only recorded here, not fixed.

## 2026-12-02 (late): the ~0.66 kHz line — diagnosis, inference-only cap (closed), training hypothesis
**Status: diagnosed; the inference-only `line_cap` loses about 0.3–0.5 PESQ on every dev set and is closed. r2-prep,
r2-ready, configs/submission.yaml and the submission repo are unchanged.**

### Diagnosis (`python scripts/gen/r2_line_diag.py` > logs/r2_line_diag.txt; arrays logs/r2_line_diag.npz)
Same input path as inference (rms_norm; v5b with level norm off, as configs/dl/gru_v5b_off.yaml). Non-speech frames =
energy VAD on the clean reference (STFT frame power < mean of the loudest 50 % of frames − 15 dB). Per bin: total mask
m · g, and output / input power with the output re-analysed by STFT (so energy that overlap-add moves between bins counts).
Prominence = bin power over the median of bins ±3.

![per-bin mask and ratio](figures/r2_line_bins.png)
(docs/figures/r2_line_bins.png, `python scripts/gen/r2_line_figure.py`; gen_unseen2_dev, non-speech frames)

- **Frequency:** bins 21–22 (656–688 Hz), about 2 bins wide. Per-file peak at bin 21 or 22 in 247 / 328 gen_unseen2_dev
  files (z10a). The pooled output prominence is 7.4 dB on gen_unseen2_dev and 3.2 dB on validation.
- **Level:** peak-bin pause power is about −28 dB relative to the output speech level (median per file; −33 dB on
  validation). 75 % of gen_unseen2_dev files have a prominence > 6 dB.
- **Not in the input or the clean reference:** prominence at bins 21–22 is −0.4 to +0.5 dB in the noisy input and
  −1.1 to −0.3 dB in the clean.
- **Leak, not added:** output / input power at bins 21–22 is about −13 dB, so the model adds nothing. The total mask
  m · g in non-speech frames is ≈ 0.33 / 0.27 (bins 21 / 22), against 0.04–0.13 in bins 17–19 and 23–24. The noise
  present in those bins is passed about 10 dB less attenuated than its neighbours.
- **Gain head near its cap:** in bins 20–23 g ≈ 1.15–1.44 (cap 1.5), against g ≈ 0.61–0.74 in bins 16–19.
- **When it appeared** (output prominence at bins 21–22 on gen_unseen2_dev; m · g at bin 21):

  | model | prominence | m · g (bin 21) | note |
  |---|---|---|---|
  | v5b | ≈ 1 dB (no line) | 0.23, flat across bins | no PESQ loss |
  | z3e | 4.4 dB | 0.16 | first model trained with the PESQ loss (train_dpesq.py) |
  | zw80 | 5.4 dB | 0.18 | |
  | z9b | 5.9 dB | 0.33 | polar gain head added: g ≈ 1.47 at bins 21–22 |
  | z10a | 7.4 dB | 0.33 | |

  This agrees with the figure README's pause measurement: z3e 470 Hz, then 610–660 Hz from zw80 on.

### Inference-only cap (`params.line_cap`, src/nrc/methods/gru_mask.py; default "off" = bit-identical, checked vs HEAD on 20 files)
The total mask in bins 21–22 is capped at the per-frame median of bins 18–25 (without 21–22), keeping the phase head.
"always" applies it in every frame; "lowspeech" applies it only in frames whose mean m over all bins is below a
threshold. Configs: configs/dl/gru_v8p2z10a_lc_{always,low02,low05}.yaml. Eval rows: clean fcf3471 (one
gen_unseen_dev row for lc_always has hash "unknown": that run was resumed after a low-memory kill).
Dev rule (fixed beforehand): highest mean of the three dev means. `python scripts/gen/r2_line_paired.py dev`
> logs/r2_line_dev.txt.

| variant | gen_unseen2_dev | gen_unseen_dev | gen_multi_dev | mean |
|---|---|---|---|---|
| z10a | 2.8850 | 3.1761 | 2.7403 | 2.9338 |
| lc_always | 2.4634 (−0.422, z −22.3) | 2.7860 (−0.390, z −20.7) | 2.2209 (−0.519, z −17.5) | 2.4901 |
| lc_low02 | 2.5142 (−0.371, z −19.6) | 2.8605 (−0.316, z −16.6) | 2.2212 (−0.519, z −16.2) | 2.5320 |
| lc_low05 | 2.4676 (−0.417, z −21.6) | 2.7776 (−0.399, z −20.3) | 2.2227 (−0.518, z −17.4) | 2.4893 |

- lc_low02 on validation scored 3.4967 (z10a 3.6920). The gate evals were stopped: no variant can pass, so none was run
  on the test sets and nothing was promoted.
- **Why the cap fails:** the leaking bins are also speech bins. Mean m is < 0.05 in 71 % of *speech* frames (most bins
  are suppressed even in speech), so "lowspeech" is almost "always". On 20 validation files, the cap removes 3.0 dB of
  speech-frame output energy at 656–688 Hz (6.7 dB in non-speech frames). A 2-bin notch in the first-formant /
  low-harmonic region costs far more PESQ than the line it removes.
- Process note: the eval queue was killed by Claude Code for low memory, but its children kept running and finished
  the dev evals plus lc_low02 validation before they were stopped by hand (the val_remix run was cut off, and no row
  was written for it).

### Hypothesis for the next training run (not tested; no training here)
The line appears with the PESQ loss (z3e) and grows with every PESQ-loss continuation, and the gain head (z9b) pushes it
to its cap. **Hypothesis:** PESQ (P.862) partly compensates a steady frequency response. Before the disturbance is
computed, it equalises the reference per Bark band by the ratio of degraded to reference power over speech-active
frames, with a limit. A steady per-band gain on 0.6–0.7 kHz, applied in every frame, is therefore mostly cancelled in
speech frames. Only its pause part counts, and pauses carry little weight in PESQ's aggregation. The loss then has
little reason to close the mask there, and keeping it open protects speech harmonics, which PESQ rewards.
- **Goodhart example for the final report:** the PESQ loss optimises the metric, not the listening experience. The
  residual line is audible in pauses but almost free under the measure being optimised.
- **Possible remedies for a future run:**
  - add a small non-speech-frame energy term (e.g. output power in frames where the clean reference is silent);
  - or penalise m · g deviating from its neighbours in non-speech frames;
  - check with this script (logs/r2_line_diag.txt format) that the bin 21–22 prominence falls without a validation loss.

## Tenth batch results 2026-12-03 (exp/r2-aug): gru_v8p2z11a promoted, gru_v8p2z11b failed on dev
Two Colab continuations of the candidate gru_v8p2z10a with training ideas from the CJY-noise-reduction review
(docs/cjy_review.md; loader options in `src/nrc/data/synth.py`, default off = bit-identical):
- **z11a** = (a) synthetic noise source p_syn 0.15 (coloured / hum + harmonics / beeps / sweeps / sirens / clicks) +
  (b) noise spectral-shape randomisation p_shape 0.5 (3–6 band smooth random EQ within ±12 dB); seed 17.
- **z11b** = (c) synthetic babble p_babble 0.15 (3–8 utterances of other speakers); seed 18.

Rule (fixed before any z11 metric, stricter for imported ideas): primary = pooled paired PESQ Δ vs z10a over
G_unseen_test + G_unseen2_test + G_multi_test (820 files) > 0 with **z ≥ 2.5**; secondary = validation ≥ −0.03,
val_remix ≥ −0.02, G_low ≥ −0.03, probe flat (range ≤ 0.02); cumulative floor vs z3e: validation ≥ 3.60, val_remix ≥ 3.46.

Weights (both load with `weights_only=True`, committed b11e334; same architecture as z10a, 9,202,965 params, 35.12 MiB):
- z11a `23de5ec475a223b812ad1fb787d2d42991b3085588216d3259bed8ab15f3333d`
- z11b `4df4e976347dc9385561aac36b7a27e43c25874c3b443de10b70c0f5334f68fc`

### Training (logs/train_log_v8p2z11{a,b}.csv; ~41 s per epoch on T4)
Selection = mean of validation, G_unseen_dev, G_multi_dev, G_unseen2_dev PESQ; z10a (epoch 0) = 3.1233.

| run | best epoch | stopped | sel | val | G_unseen_dev | G_multi_dev | G_unseen2_dev | train64 | gap |
|---|---|---|---|---|---|---|---|---|---|
| z10a (epoch 0) | | | 3.1233 | 3.6920 | 3.1761 | 2.7403 | 2.8850 | 3.9295 | 0.238 |
| z11a (syn + shape) | 62 | 102 (early stop) | **3.1359 (+0.013)** | 3.6893 (−0.003) | 3.1925 (+0.016) | 2.7615 (+0.021) | 2.9004 (+0.015) | 3.9079 | 0.219 |
| z11b (babble) | 6 | 46 (early stop) | 3.1060 (−0.017) | 3.6923 (+0.000) | 3.1587 (−0.017) | 2.7045 (−0.036) | 2.8683 (−0.017) | 3.9146 | 0.222 |

**z11b failed on dev and was closed without test evals:** its best selection (epoch 6) is already below z10a, and it
declined afterwards (epoch 46: sel 3.0741, G_multi_dev 2.6710). The synthetic babble (other LibriSpeech / challenge
speakers mixed at noise level) seems to conflict with the target speech; the external WHAM! babble already in the pool
is real cafe babble. No test-set number exists for z11b.

### z11a vs z10a (eval.py `--jobs 1 --resume`, rms_norm; rows at b11e334 and 5c6fef4)
Driver logs/r2_z11/run.sh (not committed). The known native pesq segfault hit z11a gen_low once (resumed). gen_low and
v3_test rows were first written as `b11e334-dirty` (an analysis-script edit was uncommitted while they ran); they were
rescored from the same per-file CSVs at clean 5c6fef4 (`--resume` reuses every row, no file recomputed) and the dirty
rows dropped. Every set has 0 PESQ failures. Paired analysis: `python scripts/gen/r2_z11_paired.py test gru_v8p2z11a` >
logs/r2_z11_paired.txt.

| set | z10a | z11a | Δ ± SE (z) |
|---|---|---|---|
| validation | 3.6920 / −0.01 | 3.6893 / −0.15 | −0.0027 ± 0.0064 (−0.4) |
| val_remix | 3.5492 / −0.02 | 3.5459 / −0.11 | −0.0033 ± 0.0058 (−0.6) |
| G_unseen_test (328) | 3.3066 / −0.03 | 3.3283 / −0.12 | +0.0217 ± 0.0052 (+4.2) |
| G_unseen2_test (328) | 2.9493 / 0.05 | 2.9625 / 0.03 | +0.0132 ± 0.0060 (+2.2) |
| G_multi_test (164) | 2.8997 / 0.04 | 2.9182 / 0.03 | +0.0186 ± 0.0095 (+1.9) |
| G_low (328) | 2.3445 / 0.04 | 2.3348 / 0.02 | −0.0097 ± 0.0088 (−1.1) |
| **pooled primary (820)** | 3.0823 | **3.1000** | **+0.0177 ± 0.0037 (+4.8)** |
| probe −30/−20/−10/0 dB | 3.6920 × 4 | 3.6893 × 4 (range 0) | |

Per corpus (Δ): DEMAND +0.015 (z 1.8), ESC-50 +0.029 (z 2.9), MUSAN +0.021 (z 2.5); WHAM! 2.785 → 2.801 (+0.016,
z 1.6), US8K +0.016 (z 1.5), FSD50K +0.008 (z 0.7); G_multi D+E +0.030, D+M +0.011, E+M +0.015.
Per SNR: G_unseen +0.021 / +0.017 / +0.028 / +0.021 at −5 / 0 / 5 / 10 dB; G_unseen2 +0.003 / +0.038 / −0.003 / +0.014;
G_low −0.019 (z −1.4) / −0.000 at −10 / −5 dB; validation +0.002 / −0.012 / +0.003 / −0.004 at 0 / 5 / 10 / 15 dB.

v3_test (information only; **not a clean test for z11a**, which trains on synthetic noise of related kinds;
`python scripts/gen/r2_v3_report.py gru_v8p2z10a gru_v8p2z11a v3_test` > logs/r2_z11_v3_report.txt): 3.0919 → 3.1222
(+0.030, z 3.9). Largest gains on the tonal kinds the synthesiser covers: siren +0.198 (z 2.9), hum +0.123 (z 4.1),
beeps +0.064, clicks +0.056, engine +0.045; speech-shaped −0.077 (z −1.7); babble +0.014; −10 dB +0.017, −5 dB +0.063.
Stress set skipped.

#### Rule (vs gru_v8p2z10a, plus the cumulative floor vs gru_v8p2z3e)
| criterion | z11a |
|---|---|
| primary: pooled Δ > 0, z ≥ 2.5 | pass (+0.0177, z 4.8) |
| validation Δ ≥ −0.03 | pass (−0.003) |
| val_remix Δ ≥ −0.02 | pass (−0.003) |
| G_low Δ ≥ −0.03 | pass (−0.010) |
| probe flat | pass (range 0) |
| floor: validation ≥ 3.60 / val_remix ≥ 3.46 | pass (3.6893 / 3.5459) |
| **decision** | **promoted** |

WiSE-FT: not needed (z11a passes every condition).

Reading: the spectral-shape and synthetic-noise augmentation gives a smaller but consistent gain on all three unseen
test sets (every corpus Δ ≥ 0); the gain is largest on the old ESC-50 / MUSAN corpora and on tonal kinds, as intended.
Validation, val_remix and G_low are flat within noise (G_low −0.010, z −1.1, mostly at −10 dB). WHAM! babble stays the
weakest corpus (2.801), and synthetic babble (z11b) did not help it.
