# exp/r2-final: last round-2 training batch, gru_v8p2z12a / gru_v8p2z12b (from gru_v8p2z11a)

**Status 2026-12-05: trained and evaluated; nothing passes the round-2 rule, no promotion.** The candidate stays
gru_v8p2z11a + rms_norm (sub-20261203; val 3.689, val_remix 3.546, G_unseen_test 3.329, G_unseen2_test 2.962,
G_unseen3_test 2.864, G_multi_test 2.919, G_low 2.335); r2-prep and the submission repo are unchanged. Results:
"Results (2026-12-05)" at the end. Branch exp/r2-final = exp/r2-aug +
r2-prep. Promotion uses the round-2 rule in CLAUDE.md (pooled G_unseen_test + G_unseen2_test + G_multi_test, z ≥ 2, plus
the secondary bounds); G_unseen3_test is reported alongside as information.

## Why
z11a's weakest cases are WHAM! babble (2.80), very low SNR and two simultaneous noises. Synthetic babble (z11b) failed on
dev and a higher external share (z10b) did not help. The challenge noise is NOISEX-92 + Nonspeech, with no babble.
- **z12a** adds more *real* recordings of busy places with people (CochlScene, TAU 2020 Mobile).
- **z12b** keeps z11a's data and loss and changes only the schedule: SGDR + SWA of the last cycles.

## Data (details, licences, hashes: docs/external_data.md, "z12 corpora")
| corpus | licence | selection | files / h | split unit | train_pool / gen_dev / gen_test |
|---|---|---|---|---|---|
| CochlScene v1.0.0 | CC BY-SA 3.0 | Cafe, Restaurant, CrowdedIndoor, SubwayStation, Street, 3 h each | 5,400 / 15.0 | user | 3,734 / 544 / 1,106 |
| TAU Urban Acoustic Scenes 2020 Mobile dev, device a | Tampere non-commercial | airport, shopping_mall, metro_station, street_pedestrian, public_square, 2 h each | 3,600 / 10.0 | recording location | 2,570 / 323 / 707 |

- Rejected: MS-SNSD (small, DEMAND / freesound duplicates), DNS noise (58 GB+, AudioSet / freesound overlap with
  FSD50K / ESC-50), QUT-NOISE (2 locations per scene: no recording-disjoint split), NOISEX-92 (the challenge's source).
- Dedup (Haitsma–Kalker, BER < 0.35, as for z10) against all 6 earlier corpora (every split), the challenge noise and the
  new files: 0 challenge matches; 16 CochlScene files (8 cross-user duplicate pairs) excluded → splits/gen/excluded_z12.txt.
  Positive control 33/40. The 18 older lists are unchanged.
- New sets: gen_unseen3_dev (seed 2030) and G_unseen3_test (seed 2029), 328 files each, cochl/tau 164/164,
  SNR −5/0/5/10 × 82, max |SNR error| 0.0004 dB (logs/r2_z12/gen_sets.log).

### Baseline on G_unseen3_test (eval.py `--jobs 4`, rows at c35637c)
| | PESQ | −5 dB | 0 dB | 5 dB | 10 dB | cochl | tau |
|---|---|---|---|---|---|---|---|
| noisy input | 1.2133 | 1.100 | 1.098 | 1.204 | 1.450 | 1.197 | 1.230 |
| gru_v8p2z11a | **2.8637** | 2.077 | 2.578 | 3.231 | 3.569 | 2.757 | 2.971 |

Hardest scenes: Restaurant 2.675, Cafe 2.692, CrowdedIndoor 2.726;
easiest public_square 3.430 (logs/r2_z12/baseline_z11a_gu3_by_corpus.txt). G_unseen3_test is harder than G_unseen2_test
(2.962) and lands on exactly the babble gap z12a targets.

### Drive package nrc_ext_z12 (logs/r2_z12/package.log)
Rebuilt 2026-12-04 at cab4d4f after deleting a partial folder: the builder now streams every noise file straight to
disk (`StreamShardWriter`, .npy bytes identical to the old writer, tested), compares the z10 rows by seek + read instead
of memory maps, and checks free memory before every corpus and stage (stop at < 1.5 GB with exit 3, no MANIFEST).
Lowest free memory during the build: 3.42 GB.

| part | size | content |
|---|---|---|
| librispeech/ | 2.602 GB | copy of nrc_ext_z10 (hash-checked) |
| noise_pool/ | 6.191 GB | 22,523 files, 8 corpora; z10's 16,219 rows unchanged (same position, same samples); cochl 3,734 / 10.37 h, tau 2,570 / 7.14 h |
| gen/ | 0.221 GB | gen_unseen_dev, gen_multi_dev, gen_unseen2_dev, gen_unseen3_dev |
| **total** | **9.015 GB (8.396 GiB)**, 2,337 files | `--verify` (separate step): 0 bad (logs/r2_z12/package_verify.log) |

Upload `data_ext/pkg/nrc_ext_z12` → `MyDrive/nrc_ext_z12` (account A). Account B: `data_ext/pkg/nrc_dev_z12` (63.1 MB)
→ `MyDrive/nrc_dev_z12`, next to its existing `MyDrive/nrc_ext_z10`.

## Runs (notebooks/colab_train.ipynb; account A z12a, account B z12b)
Order (changed 2026-12-04): **z12b starts first** on account B from Drive `nrc_ext_z10` (already there) + `nrc_dev_z12`
(gen_unseen3_dev only, 657 files / 63.1 MB, `build_ext_package.py --name nrc_dev_z12 --dev-only`), because it draws
only the six z10 corpora; **z12a follows** once `nrc_ext_z12` is rebuilt and uploaded on account A. The notebook picks
the Drive folders per config (`PACKAGES` in the setup cell), SHA-256-checks every folder against its MANIFEST.json,
asserts that `ext_mix.corpora` is in the package and that every selection set is present, and passes
`--ext-package` per config. gru_v8p2z12b.yaml now defaults to `data_ext/pkg/nrc_ext_z10`.

Both: init weights/gru_v8p2z11a.pt (fresh Adam), selection = mean PESQ of validation, gen_unseen_dev, gen_multi_dev,
gen_unseen2_dev, gen_unseen3_dev.
- **gru_v8p2z12a** (seed 19): z11a recipe, ext_mix over all eight corpora (uniform, share 0.6 → 0.075 each), lr 5e-5,
  300 epochs max, patience 20 validation points.
- **gru_v8p2z12b** (seed 20): data and loss exactly as z11a (`ext_mix.corpora` = the six z10 corpora; new corpora are
  appended to `extpool.CORPORA`, so the batch stream from nrc_ext_z12 is bit-identical to nrc_ext_z10; checked by scripts/gen/z12_leak_test.py once nrc_ext_z12 exists).
  - SGDR (Loshchilov & Hutter 2017, T_mult 1): lr = lr_min + ½(lr_max − lr_min)(1 + cos(π t / (T − 1))),
    t = global step mod T, T = 30 epochs × steps per epoch; lr_max 5e-5, lr_min 1e-6; 6 cycles = 180 epochs, no early stop.
    Stateless (computed from the global step), so resume is exact.
  - SWA (Izmailov et al. 2018): float32 running mean of the weights at the last step of each of the last 4 cycles
    (epochs 90 / 120 / 150 / 180). The accumulator lives in last.pt (resume restores it); after each snapshot swa.pt is
    written weights-only (meta swa_n, swa_epochs); at the end swa.pt is scored on the 5 selection sets → swa_eval.json.
    Buffers (feat/aux mean/std) are data statistics and must be identical across snapshots (asserted). The model uses
    GroupNorm (`conv_norm: group`, src/nrc/models/gru_mask.py), so no BatchNorm recompute; `conv_norm: batch` is refused.
  - Outputs: best.pt (plain best by selection), swa.pt, last.pt.

### T4 estimate (z11a log: 40.9 s per training epoch, 107 s per validation every 2 epochs, ~+33 s with gen_unseen3_dev)
- z12a: ~3–3.5 h if it stops near z11a's epoch 102; at most ~9.3 h for 300 epochs.
- z12b: ~5.6 h (180 epochs, no early stop).
- Each session: + ~10–15 min to copy and SHA-256-check the package.

## Tests
- z12b CPU smoke (logs/r2_z12b_smoke.log; `train_dpesq.py --config configs/dl/gru_v8p2z12b.yaml --max-steps 1
  --val-subset 3 --train-subset 3 --device cpu --threads 4 --ext-package data_ext/pkg/nrc_ext_z10`): exit 0; pool =
  the six z10 corpora; SGDR 5e-5 → 1e-6 per 2430-step cycle, SWA epochs [90, 120, 150, 180]; selection columns for all
  five sets (gu3_dev from data/gen/gen_unseen3_dev); best.pt / last.pt written.

- z12a CPU smoke (logs/r2_z12a_smoke.log; same flags, `--ext-package data_ext/pkg/nrc_ext_z12`): exit 0; pool = all
  eight corpora (cochl 3,734 / tau 2,570 files); constant lr 5e-5, 300 epochs; selection columns for all five sets.
- Loader leak + stream test (logs/r2_z12/leak_test.log; `python -I scripts/gen/z12_leak_test.py --batches 20`):
  28 cases, 0 failures: the real nrc_ext_z12 loads with eight corpora; for every corpus a train_pool rel loads and a
  gen_dev / gen_test rel is refused, as is the first rel of each excluded list; the gru_v8p2z12b batch stream (seed 20,
  20 batches) is bit-identical from nrc_ext_z12 and nrc_ext_z10.
- tests/test_r2_final.py: 5 tests pass (SGDR, schedule parsing, SWA identity / mean, SWA checkpoint weights-only,
  streamed shard writer byte-identical to ShardWriter).

## Results (2026-12-05)
Rule (CLAUDE.md, committed at bea127d before any z12 eval): primary = pooled paired PESQ delta vs gru_v8p2z11a over
G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test (1148 files) > 0 with z >= 2; secondary validation
>= -0.03, val_remix >= -0.02, G_low >= -0.03, probe flat; floor validation >= 3.60, val_remix >= 3.46.
Evals: scripts/eval.py, in-memory 16-bit, `--jobs 1 --resume` (scripts/gen/run_r2_z12_queue.sh), rows at f70e470;
gen_low segfaulted twice inside `conda run` (z12b, z12b_swa; no Python traceback) and completed on `--resume`.
Paired: scripts/gen/r2_z12_paired.py -> logs/r2_z12/paired.txt, logs/r2_z12/swa_dev.txt.

### Training (logs/train_log_v8p2z12{a,b}.csv; selection = mean of validation + 4 gen dev sets)
z11a reference (eval.py, 16-bit): validation 3.689, unseen_dev 3.194, unseen2_dev 2.900, unseen3_dev 2.736, multi_dev 2.762,
selection 3.0565.
- **z12a**: best epoch 90 (sel 3.0589; val 3.688, unseen_dev 3.192, multi_dev 2.770, unseen2_dev 2.896, unseen3_dev 2.748;
  train64 3.877, gap 0.190); early stop at epoch 130 (patience 20); sel at the last 10 points 3.025-3.049, no rise.
  Epoch 2: sel 3.0260. Gain over z11a only on unseen3_dev (+0.012) and multi_dev (+0.008).
- **z12b**: best epoch 40 (sel 3.0518, below z11a; train64 3.878, gap 0.191). SGDR cycle ends (epochs 30/60/90/120/150/180):
  sel 3.0456 / 2.9974 / 2.9065 / 3.0391 / 3.0355 / 3.0408 (val 3.666 / 3.671 / 3.621 / 3.668 / 3.654 / 3.680).
  Cycles 2-3 dipped hard (unseen3_dev 2.520 at epoch 90) and recovered; no cycle end beats z11a.
- **z12b_swa** (mean of epochs 90/120/150/180) on dev with eval.py: validation 3.6631, unseen_dev 3.1797, unseen2_dev 2.8883,
  unseen3_dev 2.7159, multi_dev 2.7501, sel 3.0394; pooled dev delta vs z11a -0.0151 (z -3.4). It includes the weak
  epoch-90 snapshot and is below both the best cycle end and z11a.

### Test (PESQ; delta vs z11a ± SE (z))
| set | z11a | z12a | z12b | z12b_swa |
|---|---|---|---|---|
| validation | 3.6893 | 3.6876 (-0.0017 ± 0.0070, -0.2) | 3.6865 (-0.0028 ± 0.0073, -0.4) | 3.6631 (-0.0262 ± 0.0143, -1.8) |
| val_remix | 3.5459 | 3.5429 (-0.0031 ± 0.0072, -0.4) | 3.5450 (-0.0009 ± 0.0059, -0.2) | 3.5392 (-0.0067 ± 0.0076, -0.9) |
| G_unseen_test | 3.3283 | 3.3289 (+0.0006 ± 0.0066, +0.1) | 3.3308 (+0.0025 ± 0.0049, +0.5) | 3.3193 (-0.0089 ± 0.0076, -1.2) |
| G_unseen2_test | 2.9625 | 2.9564 (-0.0061 ± 0.0069, -0.9) | 2.9545 (-0.0080 ± 0.0061, -1.3) | 2.9528 (-0.0097 ± 0.0059, -1.6) |
| G_unseen3_test | 2.8637 | 2.8716 (+0.0079 ± 0.0082, +1.0) | 2.8729 (+0.0092 ± 0.0063, +1.5) | 2.8501 (-0.0136 ± 0.0076, -1.8) |
| G_multi_test | 2.9182 | 2.9255 (+0.0073 ± 0.0082, +0.9) | 2.9222 (+0.0039 ± 0.0098, +0.4) | 2.9258 (+0.0075 ± 0.0104, +0.7) |
| G_low | 2.3348 | 2.3259 (-0.0089 ± 0.0089, -1.0) | 2.3228 (-0.0120 ± 0.0091, -1.3) | 2.2792 (-0.0556 ± 0.0129, -4.3) |
| **pooled primary (1148)** | 3.0324 | 3.0342: **+0.0017 ± 0.0038, z +0.46** | 3.0341: **+0.0016 ± 0.0032, z +0.51** | 3.0243: **-0.0081 ± 0.0038, z -2.14** |
| expected hidden (0.74 x G3 delta, two-point estimate) | | +0.006 ± 0.006 | +0.007 ± 0.005 | -0.010 ± 0.006 |
| probe -30/-20/-10/0 dB range | | 0.0000 | 0.0000 | 0.0000 |
| rule | | FAIL (primary) | FAIL (primary) | FAIL (primary, G_low) |

SNR (dB, validation): z12a -0.29, z12b -0.11, z12b_swa -0.02 (z11a -0.15).

### Per corpus / scene (G_unseen3_test unless noted; delta vs z11a)
- z12a (the real-recording target): CochlScene Cafe +0.030 (z 2.1), Restaurant +0.042 (z 1.2), CrowdedIndoor +0.031 (z 1.9);
  but Street -0.029, SubwayStation -0.019, TAU metro_station -0.078 (z -1.2); cochl +0.014, tau +0.002 overall.
  WHAM! (G_unseen2_test) -0.005; G_unseen2_test is slightly down on all three corpora.
- z12b: Cafe +0.024 (z 2.8), TAU street_pedestrian +0.050 (z 1.6), cochl Street -0.046; WHAM! -0.000.
- z12b_swa: down on 4 of 5 CochlScene scenes (CrowdedIndoor -0.032, SubwayStation -0.049); WHAM! -0.006.
- Per SNR: z12a's only clear gain is G_unseen3_test 5 dB (+0.022, z 2.1); the -5 dB rows are flat or down on every set
  except G_unseen_test (+0.023, z 1.8), and G_low is down for all three.

### Decision
No candidate passes the primary (best z +0.51), so no WiSE-FT (rule: only for a primary pass) and no promotion.
The targeted babble/restaurant gain of z12a is real but small and paid for on other scenes; SGDR/SWA does not help
this fine-tuning regime (the restarts at lr 5e-5 knock the model off z11a's optimum, and SWA averages in the weak
epoch-90 snapshot). The z12 weights stay on exp/r2-final for the record; configs/submission.yaml, r2-prep, tag r2-ready
and the submission repo are unchanged.
