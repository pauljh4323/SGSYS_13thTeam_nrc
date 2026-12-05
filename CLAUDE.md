# CLAUDE.md — Speech Noise Reduction Challenge 1 (traditional DSP)
## Objective
Maximize PESQ-WB (pesq==0.0.4, 16 kHz) on the hidden test; auxiliary metric SNR. Round 2 ends 2026-12-13 KST.
Current round-2 candidate (r2-prep): gru_v8p2z11a (z10a + synthetic noise + noise shape randomisation) + rms_norm / val PESQ 3.6893, SNR -0.15 dB / tag r2-ready (submission repo 074f2a1; last submitted sub-20261129 = gru_v8p2zw80; z9b sub-20261201 prepared, not submitted, tag deleted) (round 1: dsp_k 1.9884 / 12.84 dB, dsp-v7, sub-20261116).
## Rounds
- Round 1 (classical DSP only, no ML/DL) ends 2026-11-17 23:59 KST; round 2 (DL) starts 2026-11-18 KST.
- main stays classical until tag round1-final; DL work stays on dl-main until then. Round-2 plan: docs/round2_plan.md.
- Round 2 (DL allowed) 2026-11-18 to 2026-12-13 KST. Final report due 2026-12-14 (A4 ~10 pages, Malgun/Nanum Gothic 11 pt; outline docs/final_report/outline.md).
- Hidden test: 483 files, 16 kHz mono, 48000 samples, includes noise types not in train/validation. Rank = mean PESQ-WB; SNR auxiliary.
- TA env Python 3.12, torch 2.15.0+cpu, pesq 0.0.4; weights load with torch.load(..., weights_only=True); no downloads at inference; weights < 50 MB plain commit (LFS only if large).
- Output: flat output/ with exactly the input WAV names (same sr, channels, sample count), nothing else; scripts/e2e_check.py prints the 8-item notice checklist.
- README (Korean) states Python version, packages, install + inference commands, model/weight paths, main training settings, why these weights, validation PESQ/SNR, team (13조 잡음처리반), round, commit/tag.
- External data, public code, pretrained weights: allowed only if logged in docs/external_data.md (source, version, licence, split/fold, train vs validation use).
- First submission does not count toward the weekly limit; the best verified submission counts; missing/extra files or format/PESQ errors withhold the score.
- Round-2 promotion (revised 2026-12-05, before any z12 eval): primary = pooled paired PESQ delta vs current candidate (gru_v8p2z11a) on G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test (1148 files) > 0, z >= 2; secondary = validation delta >= -0.03, val_remix delta >= -0.02, G_low delta >= -0.03, level probe flat, full e2e PASS. Report expected hidden effect = 0.74 x G_unseen3_test delta (two-point estimate). WiSE-FT only for a primary-pass that fails a secondary/floor: alpha in {0.2..0.8} picked on dev only (val delta >= -0.02 and val >= 3.60, then highest mean of the 4 gen dev sets), then scored on test.
- Round-2 cumulative floor vs gru_v8p2z3e: validation >= 3.60 and val_remix >= 3.46, in addition to the per-step bounds.
- Round-2 combo rule (exp/r2-combo, fixed 2026-12-05 before any combo result): z11a + public pretrained 16 kHz SE models, no training. Families A1 waveform mix, A2 band blend, A3 phase borrowing, C1 cascade. Selection on dev only: G_unseen3_dev (main), validation for reference; one config per family. Gate vs z11a: primary = G_unseen3_test paired delta > 0 with z >= 2.5 AND pooled G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test delta > 0; secondary validation >= -0.03, val_remix >= -0.02, G_low >= -0.03, level probe -30/-20/-10/0 dB flat (range <= 0.02). Feasibility: every weight file in repo < 50 MB without LFS (fp16/split ok if load is bit-checked), torch 2.15.0 CPU, weights_only=True or documented safe load, offline, CPU wall for 483 x 3 s files <= 3 h on 4 threads, licence allows redistribution. Screen keeps top 2 by oracle max(z11a, model) gain on G_unseen3_dev; stop if none >= +0.05. No promotion here: team decides after docs/exp_r2_combo.md. G_unseen/G_multi (and maybe G_unseen2) may be in pretrained training data; G_unseen3 decides.
- Round-2 C2 rule (exp/r2-c2, fixed 2026-12-06 before any selector result): per-file hard selector among z11a / z12a / z12b / z12b_swa (no blending) from a non-intrusive predictor of PESQ_k - PESQ_z11a. Fit only on c2_train (training clean speech + train_pool noise, never validation/dev/test); gen dev sets only for tau and feature set (pooled 4-set mean gain); gen test only for the gate. Stop if the c2_train oracle (all four) < +0.04. Stage 1 (GBM) goes to the gate only if the picked tau gives >= +0.010 on G_unseen3_dev and > 0 on each other gen dev set; else stage 2 (CNN < 1 M params) once with the same condition; else close C2 and finalize z11a. Gate = combo rule above. Feasibility: 4 models + selector CPU wall for 483 files <= 1 h, each weight file < 50 MB, torch 2.15.0 CPU, weights_only=True; GBM stored as JSON (no pickle) and run in numpy. No promotion here: team decides after docs/exp_r2_c2.md.
- C2 closed 2026-12-06 (docs/exp_r2_c2.md): stage 1 GBM dev G_unseen3_dev +0.0077 (z 1.0) FAIL, stage 2 CNN CV corr 0.15-0.22 < 0.30 early stop; no gate. gru_v8p2z11a + rms_norm is the final round-2 model unless the team decides otherwise.
- Hidden-test noise is all unseen (no overlap with train/validation), so G_unseen_test is the main predictor of the hidden score (calibration in docs/leaderboard.md).
- Submission repo = github.com/pauljh4323/sig_NalS_ANd_sYS_tem-team13-NoiseRC, built only via scripts/export_submission.py from a tag on r2-prep (mapping in docs/submissions.md); never edit it by hand.
- Standings live only in docs/leaderboard.md (newest snapshot first); never copy leaderboard numbers elsewhere.
## Hard rules
- No ML/DL in the submitted algorithm. Grid-searched parameters and rule-based input-adaptive parameters are allowed.
- Clean audio for evaluation only. Output keeps sample rate, channel count, sample count, filename. No absolute paths.
- requirements.txt = pinned, pip-installable, main.py deps only. Dev tools in requirements-dev.txt.
- main = classical submission only; DL work lives on branch dl-main (never merge it into main).
- README.md must be written in Korean (commands, paths, identifiers, numbers unchanged).
## Environment
- Python via `conda run -n nrc python ...`. Conda at D:/miniconda3. Repo path has spaces: quote paths.
- Data root data/noise_reduction_challenge (--data-root / $NRC_DATA_ROOT). Secondary held-out set: data/val_remix (make_val_remix.py).
## Commands
- Submission run: `python main.py` (input/ -> output/)
- Evaluate: `python scripts/eval.py --config configs/<name>.yaml --split validation|val_remix|train [--subset N]`
- Sweep: `python scripts/sweep.py --grid configs/sweeps/<name>.yaml`
- Checks: scripts/selfcheck.py, scripts/e2e_check.py; reports: scripts/report_val.py, scripts/plot_spectrograms.py
## Rules
- Tune on train (or a train subset), confirm on validation, gate on val_remix. Never select on val_remix.
- Only scripts/eval.py produces metrics; append to results/experiments.csv with a clean hash (commit code before final evals).
- Report PESQ and SNR together (overall, per SNR, per difficulty).
- Round-1 promotion rule (revised 2026-11-11, docs/exp_dsp_g.md): full-train paired delta >= 0.003 and z >= 3, val PESQ and val_remix PESQ >= current, every probe level >= current - 0.02, main.py CPU < 180 s.
- Branch exp/<name>; merge to main only when acceptance criteria pass; tags dsp-vN (new best), sub-YYYYMMDD (only after the team confirms it was actually submitted).
- After each task append one row to docs/ai_usage_log.md (date | goal | key prompt (summary) | what AI did | verification | references).
- Add every algorithm source to docs/references.md (title, authors, year, DOI/link) marked pending until the team verifies it.
- Long outputs -> logs/. Run heavy evals one at a time. No new deps without stating why.
- Before starting or resuming any eval/training job, list running python processes (eval.py, run_*.sh, enhance.py) and stop or wait for leftovers; after a reported kill, verify the process is really gone.
