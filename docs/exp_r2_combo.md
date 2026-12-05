# exp/r2-combo: z11a + public pretrained 16 kHz SE models, no training (idea backlog C4 + A1/A2/A3/C1)

**Status 2026-12-05: stopped at the C4 oracle check. No model reaches the +0.05 threshold (best ZipEnhancer +0.0105 on
G_unseen3_dev), so no family (A1/A2/A3/C1) was built, picked or gated, and no test set was touched.** The candidate stays
gru_v8p2z11a + rms_norm (sub-20261203). r2-prep, the tags and the submission repo are unchanged. Branch exp/r2-combo =
r2-prep + exp/r2-ideas (ext_infer.py memory checks, cached MossFormerGAN outputs) + exp/r2-final (z12 eval rows).
Metrics: scripts/eval.py only (pesq 0.0.4 WB, 16 kHz, 16-bit WAVs, `--pred-dir`, `--jobs 1`), rows in
results/experiments.csv at clean hash 03ccb0a (MossFormerGAN validation: earlier row at de244ad, exp/r2-ideas A0).
Logs: logs/r2_combo/.

## Rule (CLAUDE.md "Round-2 combo rule", committed at c050fef before any combo result)
- Selection on dev only: G_unseen3_dev (main), validation for reference; one config per family.
- Screen: keep the top 2 models by oracle gain mean(max(z11a, model)) − mean(z11a) on G_unseen3_dev (not by mean PESQ);
  **stop if none has oracle gain ≥ +0.05**. The oracle is an upper bound for any per-file choice between the two outputs,
  and a fixed blend usually gets well below it.
- Gate vs z11a (not reached): primary = G_unseen3_test paired delta > 0 with z ≥ 2.5 AND pooled G_unseen_test +
  G_unseen2_test + G_unseen3_test + G_multi_test delta > 0; secondary validation ≥ −0.03, val_remix ≥ −0.02,
  G_low ≥ −0.03, level probe −30/−20/−10/0 dB range ≤ 0.02. Expected hidden effect = 0.74 × G_unseen3_test delta.
- Feasibility: every weight file in the repo < 50 MB without LFS, torch 2.15.0 CPU, weights_only=True or a documented
  safe load, offline, CPU wall for 483 × 3 s files ≤ 3 h on 4 threads, licence allows redistribution.

## C4 screen (G_unseen3_dev 328 files, validation 164; z11a = 2.7362 / 3.6893)
| model | G_unseen3_dev PESQ / SNR dB | validation PESQ | corr per-file PESQ (Δ vs noisy) with z11a, G3 dev | oracle gain G3 dev / val | files where model > z11a (G3 dev) | params | checkpoint | CPU wall s/file (4 thr) | licence |
|---|---|---|---|---|---|---|---|---|---|
| MossFormerGAN_SE_16K | 2.1898 / 12.22 | 3.1351 | 0.910 (0.890) | **+0.0081** / +0.0046 | 4.0 % | 3.13 M | 38.8 MB (+ 97.6 MB discriminator, not needed) | 11.1 | Apache-2.0 |
| MP-SENet g_best_dns | 2.1835 / 11.63 | 3.1758 | 0.900 (0.878) | **+0.0086** / +0.0157 | 4.6 % | 2.26 M | 9.1 MB | 3.1 | MIT |
| ZipEnhancer 16k base | 2.1556 / 2.22* | 3.0803 | 0.871 (0.845) | **+0.0105** / +0.0125 | 5.2 % | 2.04 M | 8.4 MB | 2.7 | Apache-2.0 |
| FRCRN_SE_16K | not screened | — | — | — | — | — | 161 MB | ~45 | Apache-2.0 |

\* ZipEnhancer's published pipeline writes its output at the internal −25 dB normalised level and does not restore the
input level, so its course SNR is low. PESQ does not depend on level.

- **Result: KEEP none → STOP** (logs/r2_combo/screen.txt). The best oracle gain (+0.0105) is a fifth of the threshold.
  Even a per-file oracle choosing among z11a and all three models gains only +0.0129.
- Every model is about 0.55 PESQ below z11a on G_unseen3_dev on average (mean per-file deficit −0.546 / −0.553 / −0.581). The
  per-file scores are highly correlated with z11a's (0.87–0.91), and the model wins on only 4–5 % of files. The few big wins
  (up to +0.65 on one file) are too rare to move the mean.
- Breakdown (logs/r2_combo/screen_breakdown.txt): the oracle gain is a little larger on CochlScene (+0.012 / +0.014 /
  +0.017) than on TAU (+0.003–0.005) and largest at −5 dB (+0.014–0.019). That is the hardest babble/restaurant SNR, but
  still far below +0.05.
- **FRCRN_SE_16K is excluded before screening:** about 45 s wall per 3 s file on 4 threads (2-file smoke test, published
  ClearVoice path), so 483 files take about 6 h. That fails the 3 h feasibility limit on its own, before adding z11a. Its
  checkpoint (161 MB, last_best_checkpoint.pt) is also over 50 MB without LFS. Screening it would have cost about 4 h of
  CPU for a model that cannot pass.
- Feasibility notes (informational, nothing passed): MossFormerGAN at 11–14 s/file is about 1.5–1.9 h for 483 files
  (inside the 3 h limit) with a 38.8 MB generator checkpoint. MP-SENet-DNS and ZipEnhancer are small (< 10 MB) and fast (~3 s/file).

### Why the combination families were not tried
A1 (waveform mix), A2 (band blend), A3 (phase borrowing) and C1 (cascade) all combine the two outputs file by file
with fixed weights. With an oracle ceiling of +0.008 to +0.011, the best fixed rule would land at roughly zero or
below on dev, and the G_unseen3_test gate needs z ≥ 2.5. The rule fixed the stop in advance, so these were not run. Tooling stays for the record:
scripts/gen/r2_combo.py (A1 w 0.5–0.9; A2 27 band-weight configs < 1 / 1–4 / > 4 kHz in {0.5, 0.7, 0.9}; A3; C1 both
orders; LS gain a = ⟨o, y⟩ / ⟨o, o⟩; level-probe inputs) and scripts/gen/r2_combo_paired.py (screen / dev pick /
gate). tests/test_r2_combo.py: 3 tests pass (LS match, STFT round trip, A2 = A1 at equal weights, grid size).

## Contamination (as documented by each source; read the screen numbers with this in mind)
| set | noise | MossFormerGAN | MP-SENet g_best_dns | ZipEnhancer |
|---|---|---|---|---|
| validation | NOISEX-92 + Nonspeech | not documented | unknown | unknown |
| G_unseen_test / G_multi_test | DEMAND, ESC-50, MUSAN | likely (VB-DEMAND / DNS) | likely (DNS noise: AudioSet + freesound + DEMAND) | likely (DNS 2020) |
| G_unseen2_test | WHAM!, UrbanSound8K, FSD50K | possible (freesound) | possible | possible |
| **G_unseen3_dev/test** | CochlScene, TAU 2020 Mobile | least likely | least likely | least likely |

The screen used only G_unseen3_dev (least contaminated) and validation. No test set was scored for any model in this
branch.

## Sources (pretrained models; evaluation only, never in main.py or requirements*.txt)
| model | code / weights | revision | checksum | licence | env |
|---|---|---|---|---|---|
| MossFormerGAN_SE_16K | github.com/modelscope/ClearerVoice-Studio; huggingface alibabasglab/MossFormerGAN_SE_16K | 6b3774dc; dcb1b20e | last_best_checkpoint.pt SHA-256 04bf00db…be27 | Apache-2.0 | ext_cvs |
| FRCRN_SE_16K | same repo; huggingface alibabasglab/FRCRN_SE_16K | 6b3774dc; 3766e6a64b0d8cb58f08d913d617bf129f11ed53 | last_best_checkpoint.pt SHA-256 b22256ad…3ebb | Apache-2.0 | ext_cvs |
| MP-SENet (DNS) | github.com/yxlu-0102/MP-SENet best_ckpt/g_best_dns | 89932cf | SHA-256 97a77ba6…7206 | MIT | ext_mpsenet |
| ZipEnhancer | modelscope.cn iic/speech_zipenhancer_ans_multiloss_16k_base (code in modelscope 1.20.1, models/audio/ans/zipenhancer.py) | master, downloaded 2026-12-05 | pytorch_model.bin SHA-256 b1889691…195f | Apache-2.0 (model card) | ext_zip (new: Python 3.10, torch 2.5.1+cpu, modelscope 1.20.1, numpy 1.26.4, setuptools < 70, oss2, pillow) |

Full hashes are in docs/external_data.md; paper references are in docs/references.md (pending verification). Idea sources: team-internal
backlog items C4, A1, A2, A3, C1 (13조).

## Run notes
- The first inference queue (`scripts/gen/run_r2_combo_infer.sh`) was stopped by the host for low system memory during
  MossFormerGAN on G_unseen3_dev (63 of 328 files done). No orphan processes were left. The run resumed in foreground chunks
  of 40 files (`ext_infer.py --max-files 40`), checking for running Python processes and free memory (≥ 1.5 GB) before each
  chunk. Free memory stayed between 4.6 and 5.3 GB.
- z11a 16-bit outputs for all sets (scripts/enhance.py, 0 clipped samples) and every external output are cached under
  outputs/ (git-ignored). Checkpoints stay under data_ext/ (git-ignored).

## Decision
Stopped at the screen as the rule requires. With an oracle ceiling of about +0.01, combining z11a with these public
16 kHz models cannot produce a robust hidden-proxy gain. Nothing to promote. The expected hidden effect is not defined (no gated config).

## Follow-up (2026-12-05): z11a vs the z12 models, per-file correlation and oracle (dev + validation, no inference)
These come from the existing eval.py per-file CSVs only (scripts/gen/r2_combo_z12_oracle.py → logs/r2_combo/z12_oracle.txt). No test set
was read. **Coverage gap:** z12a and z12b were scored per file on validation only. Their gen-dev scores exist only as set
means in the training logs, so their gen-dev oracle and correlation (and the z11a + all-three oracle on gen dev) cannot be computed
without running inference. z12b_swa has per-file CSVs on all four gen dev sets.

| set | model | PESQ (z11a) | delta | corr per-file Δ vs z11a | oracle max(z11a, m) gain | files m > z11a |
|---|---|---|---|---|---|---|
| G_unseen3_dev | z12b_swa | 2.7159 (2.7362) | −0.0202 | 0.976 | +0.0338 | 44.8 % |
| G_unseen_dev | z12b_swa | 3.1797 (3.1941) | −0.0144 | 0.972 | +0.0344 | 57.0 % |
| G_unseen2_dev | z12b_swa | 2.8883 (2.9004) | −0.0121 | 0.981 | +0.0318 | 50.9 % |
| G_multi_dev | z12b_swa | 2.7501 (2.7624) | −0.0123 | 0.962 | +0.0336 | 53.0 % |
| validation | z12a | 3.6876 (3.6893) | −0.0017 | 0.980 | +0.0249 | 47.6 % |
| validation | z12b | 3.6865 | −0.0028 | 0.978 | +0.0217 | 50.6 % |
| validation | z12b_swa | 3.6631 | −0.0262 | 0.925 | +0.0205 | 51.2 % |
| validation | z11a + all three | — | — | — | +0.0380 | — |

- These sibling models correlate far more with z11a (0.93–0.98) than the public models do (0.87–0.91). They win on about
  half the files, so their oracle gain (+0.02 to +0.034) is 2–4× the public models' (+0.008 to +0.011). It is still below the +0.05 screen
  threshold, and an oracle is an upper bound: a fixed per-file rule without clean audio would get only a fraction of it.
- **z12a vs z11a by validation noise category** (n ≥ 3; none significant): ahead on factory +0.033 (z 1.3, n 5),
  aircraft_cockpit +0.013 (n 14), phone_dialing +0.009 (n 4), traffic_vehicle +0.007 (n 9), military_vehicle +0.004 (n 5) and
  vehicle_interior +0.180 (n 3, one large file). Behind on destroyer_engine −0.110, shower/hf_channel −0.061, alarm_siren
  −0.019 (n 23), wind −0.005 (n 26), machine −0.003 (n 34). On test data (exp/r2-final, already reported there) z12a was ahead
  on CochlScene Cafe / Restaurant / CrowdedIndoor; that per-corpus view on dev would need z12a dev inference.

## Rule for the z12 combo step (fixed 2026-12-06, committed before any z12a/z12b gen-dev scoring)
Inputs: z12a and z12b inferred and scored per file on the four gen dev sets (scripts/enhance.py + eval.py --from-outputs,
16-bit WAVs cached under outputs/, git-ignored); z12b_swa outputs re-written for G_unseen3_dev (its scores exist).
- (a) If the oracle gain mean(max(z11a, z12a, z12b, z12b_swa)) − mean(z11a) on G_unseen3_dev ≥ +0.05: design C2 next
  (nothing else is run here).
- (b) Else, A1 waveform mix w·z11a + (1 − w)·LS(z12 model) (a = ⟨o, y⟩ / ⟨o, o⟩), w in 0.5..0.9 step 0.1, for each of z12a,
  z12b, z12b_swa (15 configs), scored on G_unseen3_dev only; pick the single highest G_unseen3_dev paired delta vs z11a.
  If that delta ≥ +0.01: gate it with the CLAUDE.md "Round-2 combo rule" (G_unseen3_test z ≥ 2.5, pooled four-set
  delta > 0, validation ≥ −0.03, val_remix ≥ −0.02, G_low ≥ −0.03, level probe range ≤ 0.02).
- (c) Otherwise: close the combo experiments.
The oracle table (each pair z11a + one z12 model, and all four) is reported for every gen dev set; only G_unseen3_dev decides.

## z12 combo step results (2026-12-06; rule above, committed at 61fe28f)
z12a / z12b: scripts/enhance.py → 16-bit WAVs (0 clipped) → eval.py --from-outputs on the 4 gen dev sets (rows at clean
hash 61fe28f; gen-dev means match the training-log values). z12b_swa: existing eval.py per-file CSVs. No test set read.
Oracle gain mean(max(...)) − mean(z11a) (scripts/gen/r2_combo_z12_oracle.py → logs/r2_combo/z12_oracle.txt):

| set (n) | z11a | z12a Δ / corr / oracle | z12b Δ / corr / oracle | z12b_swa Δ / corr / oracle | z11a + all three | three z12 only |
|---|---|---|---|---|---|---|
| **G_unseen3_dev (328)** | 2.7362 | +0.0124 / 0.969 / +0.0537 | +0.0082 / 0.978 / +0.0411 | −0.0202 / 0.976 / +0.0338 | **+0.0753** | +0.0651 |
| G_unseen_dev (328) | 3.1941 | −0.0019 / 0.980 / +0.0375 | −0.0157 / 0.987 / +0.0240 | −0.0144 / 0.972 / +0.0344 | +0.0583 | +0.0465 |
| G_unseen2_dev (328) | 2.9004 | −0.0037 / 0.981 / +0.0398 | −0.0166 / 0.984 / +0.0273 | −0.0121 / 0.981 / +0.0318 | +0.0600 | +0.0507 |
| G_multi_dev (164) | 2.7624 | +0.0074 / 0.971 / +0.0430 | +0.0033 / 0.959 / +0.0401 | −0.0123 / 0.962 / +0.0336 | +0.0697 | +0.0593 |
| validation (164) | 3.6893 | −0.0017 / 0.980 / +0.0249 | −0.0028 / 0.978 / +0.0217 | −0.0262 / 0.925 / +0.0205 | +0.0380 | +0.0315 |

(corr = per-file Δ-vs-noisy correlation with z11a; "three z12 only" = oracle over z12a/z12b/z12b_swa, still vs z11a.)
- z12a vs z11a per corpus (gen dev; none significant): CochlScene +0.022 (z 1.4), TAU +0.003, MUSAN +0.014, esc50+musan
  +0.024 (z 1.6), demand+esc50 +0.012; behind on ESC-50 −0.018 (z −1.4), demand+musan −0.013, WHAM −0.005, FSD50K −0.004,
  US8K −0.003, DEMAND −0.001. z12b: CochlScene +0.017, demand+esc50 +0.019, esc50+musan +0.013; behind on DEMAND −0.022 (z −2.1),
  MUSAN −0.018, WHAM −0.025.

A1 dev sweep, w·z11a + (1 − w)·LS(z12), G_unseen3_dev (scripts/gen/r2_combo_z12_a1.py → logs/r2_combo/z12_a1_dev.txt;
eval.py --pred-dir at clean hash b466786; sanity: z11a's own cached WAVs via --pred-dir = 2.7362, identical):

| w_z11a | z12a Δ (z) | z12b Δ (z) | z12b_swa Δ (z) |
|---|---|---|---|
| 0.5 | −0.0108 (−1.4) | −0.0077 (−1.1) | −0.0189 (−2.6) |
| 0.6 | −0.0082 (−1.3) | −0.0096 (−1.6) | −0.0149 (−2.8) |
| 0.7 | −0.0078 (−1.1) | −0.0085 (−1.6) | **−0.0059 (−1.3)** |
| 0.8 | −0.0115 (−1.9) | −0.0108 (−1.9) | −0.0088 (−1.6) |
| 0.9 | −0.0150 (−3.0) | −0.0123 (−2.0) | −0.0126 (−1.8) |

- All 15 mixes are below z11a; the best (z12b_swa, w 0.7) is −0.0059. Even w 0.9 loses 0.012–0.015, so mixing two
  GRU-mask outputs at the waveform level costs PESQ by itself (the cause was not investigated). A1 would not have met (b) anyway.
- **Rule outcome: (a) applies.** The all-four oracle on G_unseen3_dev is +0.0753 (≥ +0.05), so the next step is a C2
  design (a per-file or per-frame chooser among z11a/z12a/z12b/z12b_swa that does not use clean audio). That design
  is not built here, nothing was gated and no test set was scored. An oracle is an upper bound; the z12a pair alone is
  +0.054 and the three z12 models without z11a +0.065. The candidate stays gru_v8p2z11a + rms_norm.
