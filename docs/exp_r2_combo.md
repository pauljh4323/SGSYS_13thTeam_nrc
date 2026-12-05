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
