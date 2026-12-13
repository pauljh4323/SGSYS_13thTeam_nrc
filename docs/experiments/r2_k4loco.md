# exp/r2-k4loco — K=4 fusion with TF-Locoformer DNS (teammate ideas I13 + I15) vs P2-ens

Branch `exp/r2-k4loco` from `r2-prep` b507439 (P2-ens = r2-ready 93fac5d, submission repo a87ef9e, tag sub-20261213,
not yet submitted). 2026-12-13 KST, last scored submission of round 2.

## Source (team-internal, not merged)
- Teammate branch `CJY-ideas` of the submission repo (CHOI JUNYEONG, a55d483), fetched read-only as
  `refs/remotes/cjy/CJY-ideas`. Read: `docs/ideas/I13_k4_locoformer.md`, `docs/ideas/I15_k4_postfilter_wide.md`,
  `docs/ideas/I01_p2_level_fix.md`, `evidence/i13_k4_locoformer/apply/*`, `evidence/i13_k4_locoformer/val_164/*`.
- Taken: inference steps of their `p2_fusion.py` / `tflocoformer/__init__.py` (re-written here), K=4 post-filter weights
  `post_k4_ch96_seed2_step6000.pt` (2,711,533 B, sha256 7a3275e28f741708...) -> `weights/post_k4_ch96.pt` and
  `post_k4_ch64_seed3_step6000.pt` (1,221,357 B, f4f2cb4493f0431e...) -> `weights/post_k4_ch64.pt` (I15 "차선": ch 64
  seed 3). Not taken: their training code, the `rotary-embedding-torch` / `einops` / `packaging` requirements.
- TF-Locoformer code and DNS weights from the official MERL repository (not from the teammate's LFS copy):
  github.com/merlresearch/tf-locoformer @ 7a615460d347ff7334a13dbb831d16280da72cdc, Apache-2.0; checkpoint
  `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth`, 59,972,116 B, sha256 6ffa518f...1666
  (same bytes as the teammate's file). Vendored as plain PyTorch (src/nrc/ext/tflocoformer/SOURCE.md); weights split
  bit-exactly into `weights/tfloco_dns_1.pt` (29,976,241 B) and `_2.pt` (29,974,125 B), each < 50 MB, weights_only.
- Teammate's own numbers (their proxy v5hu 400 and v4-even 242; steps chosen on v5hu): P2 3.6165, K4 3.777,
  K4-ch96 3.8129 (1 seed), ch64 +0.021 over K4 (2 seeds). Their CPU run of the kit on our validation split (164,
  torch 2.15.0+cpu, `val_164/run_log.txt`): P2 3.8431 (3.8823 with peak 0.9), K4-ch48 3.8541 (3.9570), K4-ch96 3.7833
  (3.9859 with peak 0.9); SNR about -3.5 dB with peak 0.9.

## Candidate definition (team decision 2026-12-13, before any result here)
The teammate's kit scales every output to peak 0.9 before the 16-bit write (I01, `out_peak: 0.9`); without it, ch96 is
below P2 on their validation run. The team chose to gate the kit as specified: candidate = K=4 post-filter
(ch96 or ch64) + TF-Locoformer 4th candidate + `out_peak 0.9` (`configs/post/k4_ch96.yaml`, `k4_ch64.yaml`). P2-ens
is the baseline exactly as exported (no peak scaling). A control "P2-ens + peak 0.9" is scored for information only
(how much of any gain is the peak scaling), never for the decision.

## Port check (step 3, before the gate)
`main.py --config configs/post/k4_ch96.yaml` on the first 20 validation files (sorted names = the teammate's order),
PESQ-WB per file vs their `val_perclip.csv` column `pesq_ch96_peak09`: every file within 0.01, else stop and keep P2-ens.

## Gate rule (committed before any candidate result on these sets)
Paired per file vs P2-ens = `outputs/r2g3_p2ens/eval_<set>_pred[_gain<g>dB].csv` (exp/r2-gate3 run, 9bcb494; main.py
P2-ens = these outputs within 1 LSB), eval.py PESQ-WB pesq 0.0.4, z = mean / (sd / sqrt n) as in r2_gate3_paired.py.
- Primary: G_unseen3_test (328) delta > 0 with z >= 2.5.
- Secondary: validation (164) delta >= -0.03; level probe flat = range of mean validation PESQ over input
  -30 / -20 / -10 / 0 dB <= 0.02 (same definition as gate3; MP-SENet / ZipEnhancer from the 0 dB caches as in gate3,
  z11a and TF-Locoformer on the gained input); no clipping = 0 clipped samples in every candidate output and eval.py
  clipped = 0.
- Choice: if both pass and ch96 G_unseen3_test delta >= ch64 delta -> ch96; else ch64 if it passes; else none
  (P2-ens stays final). Read literally, as written in the task: ch96 passing while ch64 fails is not covered by
  "ch96 if both pass ... else ch64 if it passes" -> ambiguous -> P2-ens stays (recorded here before results).
- Report only (if time allows, not gating): G_multi_test, val_remix; control P2-ens + peak 0.9 on G_unseen3_test and
  validation.
- Cutoff A: gate not finished by 19:00 KST -> stop, P2-ens stays final. Cutoff B: full e2e not passed by 22:00 KST ->
  stop, P2-ens stays final. Thresholds are not changed after results. Anything ambiguous -> P2-ens.
- Pipeline for the gate: `scripts/gen/r2_k4_infer.py` (z11a and TF-Locoformer once per file, TF-Locoformer output cached
  under outputs/ext_tfloco/, main.py's 16-bit writer), then `scripts/eval.py --pred-dir`, then
  `scripts/gen/r2_k4_paired.py`.

## Results (2026-12-13) — STOP at cutoff A, gate incomplete, P2-ens stays final
- Port check PASS: main.py K4-ch96 on the first 20 validation files vs the teammate's `pesq_ch96_peak09`: max |diff|
  0.0008, mean 3.8347 = 3.8347 (logs/r2_k4loco/port_check_ch96.txt). Vendored TF-Locoformer = upstream with the real
  rotary-embedding-torch / einops: bit-identical on 2 files (logs/r2_k4loco/vendor_check.txt).
- CPU (main.py --timing, 20 validation files, 4 threads, torch 2.14.1): 23.3 s/file (z11a 0.19, MP-SENet 4.46,
  ZipEnhancer 4.20, TF-Locoformer 13.48, post-filter 0.94); 483 files ~3.1 h. Later in the afternoon the same machine
  ran TF-Locoformer at 22 s/file (gate log), i.e. ~4.5 h for 483.
- Gate run (scripts/gen/run_r2_k4.sh, 13:38 -> killed 18:46 by the session's low-memory guard while the -20 dB probe
  was at 100/164; -10 dB and the 0 dB re-score never ran). Not restarted: at 18:54 the gate could not finish by 19:00.

| set (paired vs P2-ens) | n | P2-ens | K4-ch96 | K4-ch64 | control P2-ens + peak 0.9 (report only) |
|---|---|---|---|---|---|
| G_unseen3_test (primary) | 328 | 3.1670 | 3.3346, +0.1676 (z 16.3) | 3.3327, +0.1657 (z 15.9) | 3.2125, +0.0455 (z 9.1) |
| validation | 164 | 3.8584 | 3.9859, +0.1275 (z 11.5) | 3.9769, +0.1185 (z 10.5) | 3.9024, +0.0439 (z 6.1) |
| probe validation -30 dB input | 164 | 3.8584 | 3.9707 | 3.9551 | - |
| probe -20 / -10 / 0 dB | 164 | 3.8590 / 3.8590 / 3.8584 | not finished | not finished | - |
| clipped samples | | 0 | 0 | 0 | 0 |

- Partial probe: |-30 dB - validation| = 0.0152 (ch96), 0.0218 (ch64, already above the 0.02 bound if the 0 dB value
  equals validation). Primary and validation secondary pass for both; the probe criterion is undecided, so the rule
  gives no PASS. Per cutoff A, no promotion, no e2e, no tag change: P2-ens (submission repo a87ef9e, tag
  sub-20261213) stays the final submission.
- SNR with peak 0.9 is about -3.3 to -3.6 dB (P2-ens -0.02 dB on validation), as the teammate reported.
- Not run: G_multi_test, val_remix (report only).
- The level sensitivity seen at -30 dB comes from TF-Locoformer (no input normalisation) and/or the post-filter; it is
  the open question for any later use.

## Evening run (2026-12-13, team decision to override cutoff A for K4-ch96 only) — probe FAIL, P2-ens stays final
- Team rule for the reduced probe (set before this run): ch96 only, first 40 validation files (rows of
  validation/samples.csv = the order the probe caches were computed in), input -20 / -10 / 0 dB plus the existing
  -30 dB and normal-level outputs; pass if the range of mean PESQ across all levels on those 40 files is <= 0.02,
  else report and stop. Hard stop 23:00 KST for any tag change.
- -10 dB: 40 new TF-Locoformer runs (19.1-20.2 s/file); -20 dB from the afternoon cache; scored with eval.py --first 40
  (`--first` = first N rows of samples.csv, added for this; logs/r2_k4loco/eval_ch96_probe40_gain*dB.log).

| input level (first 40 files) | K4-ch96 | clipped | P2-ens (ref) |
|---|---|---|---|
| -30 dB | 4.1162 | 0 | 4.0004 |
| -20 dB | 4.1344 | 0 | 4.0004 |
| -10 dB | 4.1399 | 0 | 4.0004 |
| 0 dB | 4.1398 | 0 | 4.0004 |
| normal | 4.1398 | 0 | 4.0004 |

- Range 0.0237 > 0.02 -> **PROBE FAIL** (logs/r2_k4loco/probe40.txt). The -20 dB to normal range is 0.0055; the drop is
  at -30 dB input (very quiet recordings), where K4-ch96 loses 0.024 while P2-ens is flat. Threshold not changed.
- Stop at 19:18 KST: no promotion, no e2e, no export, no tag change. P2-ens (submission repo a87ef9e, tag sub-20261213)
  stays the final submission. Even at -30 dB, K4-ch96 is above P2-ens on these 40 files (4.116 vs 4.000); the failure
  is the committed flatness criterion, not a loss against P2-ens.

## Exception to the level-probe rule (team decision 2026-12-13, 20:xx KST): promotion attempted, not completed (see e2e below)
- Rule (unchanged, committed a7b29bf): level probe flat = range of mean validation PESQ over input levels <= 0.02.
- Observed (reduced probe, first 40 validation files): range 0.0237 (-30 dB 4.1162 / -20 dB 4.1344 / -10 dB 4.1399 /
  0 dB 4.1398 / normal 4.1398).
- Reason for the exception: the excess comes only from the -30 dB input, and K4-ch96 is above P2-ens at every level on
  the same files (P2-ens 4.0004 at all levels); primary G_unseen3_test +0.168 z 16.3, validation +0.128.
- The rule above is not edited; this is a documented one-off exception, decided by the team after the result.
- Promotion: branch promote/r2-k4ch96 (scratchpad promote_k4.py changes: list-valued tfloco_weights = the two shards,
  exporter ships src/nrc/ext/tflocoformer + K4 canonical config / header, e2e_check also checks list-valued weights).

## Full e2e of the K4-ch96 export: FAILED; no promotion (2026-12-13, finished after the 23:00 hard stop)
- Run by the user in a separate PowerShell window, 20:2x-22:10 KST (log logs/r2_k4loco/e2e_k4ch96.log), on the scratch
  export of promote/r2-k4ch96 6b278b0 (export commit e6f6443).
- Result: **E2E FAILED, 2 failing checks**: (a)==(b) bit-identical (local vs fresh clone, 20/20 files differ) and
  (a)==(c) bit-identical (local vs run from cwd=outputs/, 20/20 differ). Checklist 1 FAIL (3/4), items 2-8 PASS.
- Size of the mismatch: max |diff| 1 LSB, 363 of 960,000 samples. (a) and the fresh-venv run (d) are both
  `--timing` runs and are bit-identical; (b) and (c) are not `--timing` runs. Likely cause, not verified: the
  `--timing` path gives slightly different float results in the K4 pipeline (with P2-ens these runs were bit-identical).
- Fresh-venv 164-file run (Python 3.12.16, torch 2.15.0+cpu): validation PESQ-WB 3.9859, SNR -3.56 dB, 0 failed,
  0 clipped, 25.3 s/file (TF-Locoformer 15.0, MP-SENet 4.5, Zip 4.6, z11a 0.14, post 1.15). Robustness 23/23,
  PESQ finite on 164/164.
- The e2e failed and the session only resumed at 23:33 KST, after the hard stop, so step 4 was not done.
  **No tag changed in either repo**: r2-ready stays 93fac5d, sub-20261213 stays a87ef9e, r2-p2ens was not created,
  and nothing was exported to the submission repo. P2-ens remains the final submission. promote/r2-k4ch96 is kept
  unmerged as a record. Its README and submission template describe K4-ch96 and were never shipped.
