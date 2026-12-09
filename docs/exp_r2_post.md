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

## P1 / P2 result (2026-12-09; logs/r2_post/gate.txt, listen.txt, train/p{1,2}_train_log.csv)
Status: **both pass the statistical gate (primary + secondary + probe). P2's feasibility is not established: CPU time
depends on machine load, and the two pretrained models have not been run in the TA environment. Not promoted; the team decides.**
Local env: torch **2.14.1** CPU (not 2.15.0), pesq 0.0.4; z11a in-process (float), post-filter output 16-bit, scored with
eval.py --pred-dir. Ext outputs of MP-SENet DNS / ZipEnhancer = cached 16-bit outputs from exp/r2-combo (torch 2.5.1 envs).

**Training (Colab, 16,000 steps, both finite, no divergence, so lambda_mrstft stayed 0).** Selected checkpoint = best.pt =
max G_unseen3_dev = step 1000 for both. These are the rule's checkpoints, committed as weights/post_p1.pt (169,218 params, 0.65 MB,
sha256 3f32e835…) and weights/post_p2.pt (171,093 params, 0.66 MB, fa3e99fe…). torch.load(weights_only=True) OK.
- P1: train-log G3 dev 2.736 (step 0 = z11a) -> 2.747 (step 1000) -> 2.641 (step 16000). The train torch-pesq MOS rises
  3.60 -> 3.73 while dev falls, so P1 overfits the training proxy after about 1 epoch.
- P2: G3 dev 2.586 (step 0; the fusion is not identity at init) -> 2.987 (step 1000) -> 2.894. Train MOS 3.77 -> 3.91.
  Same early-peak pattern.
- Local re-score of the selected checkpoints on G3 dev: P1 2.7722, P2 3.0054. The training eval gave 2.7474 / 2.9865 on the
  cached 16-bit z11a dev outputs; locally z11a runs in-process as float, as main.py would. The selection is unchanged.

| set (n) | z11a PESQ / SNR | P1 PESQ / SNR | P1 delta ± SE (z) | P2 PESQ / SNR | P2 delta ± SE (z) |
|---|---|---|---|---|---|
| G_unseen3_dev (328, selection) | 2.7362 | 2.7722 / +0.06 | +0.036 | 3.0054 / +0.10 | +0.269 |
| validation (164) | 3.6893 / −0.15 | 3.6968 / −0.12 | +0.0075 ± 0.0046 (1.6) | 3.8437 / −0.02 | +0.1544 ± 0.0110 (14.1) |
| val_remix (328) | 3.5459 / −0.11 | 3.5609 / −0.09 | +0.0149 ± 0.0034 (4.4) | 3.7154 / +0.00 | +0.1695 ± 0.0091 (18.6) |
| G_unseen_test (328) | 3.3283 / −0.12 | 3.3501 / −0.10 | +0.0218 ± 0.0025 (8.7) | 3.6026 / −0.01 | +0.2743 ± 0.0109 (25.2) |
| G_unseen2_test (328) | 2.9625 / +0.03 | 2.9967 / +0.04 | +0.0342 ± 0.0033 (10.2) | 3.2691 / +0.10 | +0.3066 ± 0.0103 (29.9) |
| G_unseen3_test (328) | 2.8637 / +0.06 | 2.8995 / +0.06 | +0.0358 ± 0.0059 (6.0) | 3.1436 / +0.10 | +0.2799 ± 0.0107 (26.2) |
| G_multi_test (164) | 2.9182 / +0.03 | 2.9473 / +0.04 | +0.0290 ± 0.0051 (5.7) | 3.2950 / +0.10 | +0.3767 ± 0.0146 (25.8) |
| G_low (328) | 2.3348 / +0.02 | 2.3559 / +0.03 | +0.0211 ± 0.0069 (3.0) | 2.5946 / +0.06 | +0.2598 ± 0.0125 (20.9) |
| pooled 4 test sets (1148) | | | +0.0304 ± 0.0022 (13.8) | | +0.2998 ± 0.0057 (52.2) |
| probe −30/−20/−10/0 dB (validation) | | 3.6968 ×4, range 0.0000 | | 3.8437 ×4, range 0.0000 | |

- G_unseen3_test per corpus: P1 cochl +0.031 (z 3.8), tau +0.041 (z 4.7); P2 cochl +0.321 (z 19.3), tau +0.239 (z 18.7).
  Per SNR −5/0/5/10 dB: P1 +0.045/+0.040/+0.035/+0.023; P2 +0.330/+0.328/+0.270/+0.193. The gain is largest at low SNR.
- **SNR:** no PESQ/SNR trade-off. SNR stays at z11a's level (±0.1 dB; P2 is +0.04 to +0.13 dB higher) because the
  output is scaled back to z11a's own level and z11a's phase-decorrelated waveform keeps SNR near 0 dB. For reference, MP-SENet DNS
  alone has SNR 11.6 dB / PESQ 2.18 on G3 dev, and ZipEnhancer has 2.2 dB / 2.16. Alone, both are far below z11a's PESQ (2.74).
  P2 (3.01) is above all three: the fusion combines them, it does not simply pass one model through.
- **Expected hidden effect** (0.74× cross-family / 1.66× within-family G_unseen3_test delta): P1 +0.026 / +0.059;
  P2 +0.207 / +0.465.
- **Probe caveat:** for P2 the probe reuses the cached 0 dB MP-SENet / ZipEnhancer outputs. Both models normalise the input level,
  but their level behaviour is not tested here. Probe inputs are float (not re-quantised to 16 bit).
- **Gate (rule above): P1 PASS, P2 PASS** (primary G3 test > 0, z >= 2.5, pooled > 0; validation / val_remix / G_low
  above their floors; probe range 0.0000).

**Feasibility (rule: weight files < 50 MB, CPU <= 1.5 h for 483 × 3 s files, offline, torch 2.15.0, weights_only).**
- P1: 0.65 MB, plain torch. z11a + post-filter = 1.03 s/file wall on 4 threads (mean over 2789 files of the runs above), so 483
  files take about 8 min. Within the limit. The main.py path is not built yet; this is the r2_post_infer path (same calls).
- P2: post-filter 0.66 MB, MP-SENet g_best_dns and ZipEnhancer < 10 MB each. z11a + post-filter is 1.18 s/file. The model
  stages were measured in their own envs (ext_infer.py, 4 threads):
  - **Best case** (cached runs on dev/validation): MP-SENet 3.1 + Zip 2.7 + 1.2 ≈ 7.0 s/file, about 56 min for 483 files.
  - **Today** (dedicated runs, scripts/gen/run_r2_post_cpu.sh): MP-SENet DNS 11.3 s/file over 140 files, ZipEnhancer
    8.1 s/file over 40 files, about 20.6 s/file, about 2.8 h.

  Today's MP-SENet CPU-seconds per file rose from 12.8 to 36 over the run on identical 3 s inputs (throttling or contention),
  so I stopped the full 483-file measurement: it would measure the machine state, not the model. **The 1.5 h limit is met only on a
  quiet machine.** It must be re-measured on a reference machine before any submission. Also open: ZipEnhancer needs
  modelscope 1.20.1 / torch 2.5.1 (env ext_zip); running it in the TA env (torch 2.15.0, requirements.txt) has not been
  tried. Licences: MP-SENet MIT, ZipEnhancer Apache-2.0 (docs/external_data.md).

**Spectrograms / artifacts (5 G_unseen3_test files, docs/figures/r2_post_*.png, wavs in outputs/listen/r2_post/).** Proxies
in logs/r2_post/listen.txt (5-file mean, level-matched): residual energy in speech-absent frames z11a −42.1, P1 −42.4,
P2 −44.4 dB; musical-noise flux 3.62 / 3.49 / 3.54; log-spectral distance in speech frames 26.6 / 26.7 / 25.1 dB.
- From the spectrograms, all three keep z11a's steady low band (about 0.3–0.8 kHz) through the speech pauses.
- P1 is nearly identical to z11a, with slightly less residual.
- P2 restores more harmonic and 2–6 kHz speech detail and has the lowest residual and distortion.
- On P2's worst file (street_pedestrian −5 dB, −0.20 PESQ), P2 adds short broadband bursts near transients.

No human listening has been done yet (Claude cannot listen). The team should listen to the 5 sets in outputs/listen/r2_post/.

## Promotion of P2 (promote/r2-post-p2, 2026-12-09)
Team decision: P2 goes to the submission path. Code: `nrc.methods.p2_fusion` (configs/submission.yaml = configs/post/p2_fusion.yaml),
vendored models under src/nrc/ext/ (MP-SENet @ 89932cf MIT, ZipEnhancer from modelscope 1.20.1 Apache-2.0; LICENSE + SOURCE.md each),
plain state_dict weights weights/mpsenet_dns.pt / zipenhancer.pt (bit-identical tensors, weights_only load). z11a fallback: `main.py --z11a-only`.

**Vendoring check (scripts/verify_vendored.py, logs/r2_promote/verify_validation.csv; local env torch 2.14.1).** Run on 112 of the
164 validation files (manifest order); the job was stopped by the session for low system memory and, by team decision, not resumed.
- ZipEnhancer: bit-identical to the cached exp/r2-combo outputs (modelscope pipeline, torch 2.5.1) on 112/112 files.
- MP-SENet DNS: per-file correlation >= 0.99999999994, at most 1 LSB (16-bit) different (torch 2.14.1 vs 2.5.1 numerics), 0/112 bit-identical.
- P2 (main.py write path, nrc.io.to_pcm16): correlation >= 0.999997, max 1 LSB vs the cached P2 outputs; mean PESQ 3.9115 vs 3.9117 from
  the eval per-file CSV (−0.0002), max per-file |diff| 0.024. Cause: the cached P2 files were written with sf.write(float) (libsndfile's
  int16 conversion), main.py rounds round(y·32768); with the cached model outputs and sf.write, P2 reproduces the cached files
  bit-exactly (3 files checked). MP-SENet's 1-LSB difference moves PESQ by about 0.0002.
- **G_unseen3_test: the vendored models were not re-checked** (0 of the planned 40 files).

**End-to-end check (2026-12-09, logs/r2_promote/e2e_p2.log; run by the team in a separate terminal).** Candidate = scratch export of
98f2181 (submission-repo layout); `scripts/e2e_check.py --other-subset 20` at 79073bd. (d) fresh clone + fresh pip venv from
requirements.txt (Python 3.12.16, torch 2.15.0+cpu, torch_pesq / torchaudio not importable), `python main.py --timing` on all 164
validation files: failed 0, clipped 0, flat output/ with the input names, 16 kHz mono 48000 samples; eval.py PESQ **3.8430**, SNR
**−0.02 dB** (0/5/10/15 dB 3.334 / 3.661 / 3.907 / 4.040); pesq 0.0.4 finite on 164/164; robustness suite 23/23 PASS; (a)/(b)/(c)
on the first 20 files bit-identical to each other and to (d). Checklist 1-8 PASS, `E2E PASSED: 0 failing check(s)`.
The gate's validation 3.8437 (cached 16-bit model outputs, torch 2.5.1) vs 3.8430 here: 16-bit writer + torch numerics (1 LSB).

**CPU time (replaces the 1.5 h / 483-file limit with a measurement).** Machine: Intel Core i5-1240P laptop, Windows 11, AC power,
Best-performance power mode, other apps closed, torch.set_num_threads(4). Under load the clock stayed at about 1.36-1.43 GHz
(% Processor Performance ~75-80 % of the 1.7 GHz base; thermal / power limited). (d) per file: MP-SENet 16.89 s, ZipEnhancer 9.87 s,
z11a 0.35 s, post-filter 0.78 s, overall 27.92 s/file (model load 10.6 s; 164 files 4,580 s). Dev env torch 2.14.1 on 20 files:
27.23 s/file (MP-SENet 13.98, ZipEnhancer 11.53). Estimate for 483 files: 27.9 x 483 = 13,490 s = **about 3.7 h** on this machine
(z11a-only fallback: about 2 min). No separate 483-file run was made.
