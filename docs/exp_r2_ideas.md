# exp/r2-ideas: cheap local checks while z12 trains (A0 calibration, A4 high-frequency shelf)

**Status 2026-12-04: done. A4 fails on dev (no setting picked, no gate run); A0 gives a second calibration point on
G_unseen3_test.** The candidate is unchanged: gru_v8p2z11a + rms_norm (sub-20261203). Branch exp/r2-ideas = r2-prep +
exp/r2-final (gen-set tooling) + exp/r2-report (per-file CSVs). No training; main.py and configs/submission.yaml unchanged.
Metrics: scripts/eval.py only (pesq 0.0.4 WB, 16 kHz, 16-bit files), rows in results/experiments.csv at clean hashes
66de033 (A4 dev) and de244ad (A0). Logs: logs/r2_ideas/.

## A0: MossFormerGAN_SE_16K zero-shot as a second calibration point

Two teams (3조, 5조) are on the board with an identical hidden PESQ for MossFormerGAN_SE_16K zero-shot, i.e. a
deterministic public pipeline. We reproduce it to get a second (model, hidden score) pair next to our zw80 submission.

- **Code and weights:** ClearerVoice-Studio @ 6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61 (Apache-2.0), clone under
  data_ext/repos/ClearerVoice-Studio (sparse checkout `clearvoice/`; the full checkout fails on Windows: `aux.scp`).
  Checkpoint: huggingface `alibabasglab/MossFormerGAN_SE_16K` revision dcb1b20e1e44d435090072ab9b223c792ea1f624
  (Apache-2.0), `last_best_checkpoint.pt` SHA-256 04bf00db575389e1ea8b1fcca48d9efcf073e50ad170e6dd5230df3bac98be27,
  generator 3,128,639 params. Own conda env `ext_cvs` (Python 3.10, torch 2.5.1+cpu, librosa 0.10.2.post1, pydub 0.25.1,
  rotary-embedding-torch 0.8.3, numpy 1.26.4); never in requirements*.txt, never used by main.py.
- **Inference** (`scripts/gen/ext_infer.py --model mossformergan`, 4 torch threads): the README demo path unchanged,
  `ClearVoice(task='speech_enhancement', model_names=['MossFormerGAN_SE_16K'])` on each noisy wav, then
  `ClearVoice.write` (float × 32768 → `astype(int16)`, no clip). Config defaults: one-pass decoding up to 10 s, so a 3 s
  file is one pass; STFT 400 / 100 Hamming. 0 files with samples beyond int16 (nothing wrapped), 0 length mismatches.
  CPU: 13.7 s wall / 48 s CPU per 3 s file (i5-1240P; 8 threads was slower, 20 s).
- **Sets scored:** validation (164) and G_unseen3_test (328) only. The run on all five sets was stopped by a low-memory
  kill (orphaned child process stopped by hand), and the plan was changed to skip the sets that may be in its training
  data. ext_infer.py now checks free memory every 20 files (exit 3 below 1.5 GB) and runs in foreground chunks
  (`--max-files`).

### Training-data overlap (as documented)
The model card says only "trained on large scale datasets including open-sourced and private data". The README
reports VoiceBank+DEMAND test and DNS-Challenge-2020 test scores from "unified models", and the training recipe
(train/speech_enhancement) defaults to VoiceBank-DEMAND. DNS noise is AudioSet + freesound + DEMAND.

| set | noise | overlap with MossFormerGAN training | scored |
|---|---|---|---|
| validation | NOISEX-92 + Hu Nonspeech | unknown (not documented) | yes |
| G_unseen_test | DEMAND, ESC-50, MUSAN | **likely** (DEMAND in VB-DEMAND / DNS; ESC-50, MUSAN freesound-derived) | no |
| G_multi_test | DEMAND, ESC-50, MUSAN pairs | **likely** (as G_unseen_test) | no |
| G_unseen2_test | WHAM!, UrbanSound8K, FSD50K | **possible** (UrbanSound8K, FSD50K freesound-derived) | no |
| G_unseen3_test | CochlScene, TAU 2020 Mobile | unknown, least likely (dedicated scene corpora, not in DNS) | yes |

### Results (PESQ / SNR dB)
| model | validation | G_unseen3_test | G3 cochl | G3 tau | G3 −5 / 0 / 5 / 10 dB |
|---|---|---|---|---|---|
| MossFormerGAN_SE_16K | 3.1351 / 18.94 | 2.3065 / 12.87 | 2.255 | 2.358 | 1.595 / 1.983 / 2.696 / 2.952 |
| gru_v8p2zw80 (sub-20261129) | 3.6393 / — | 2.7442 / 0.60 | 2.576 | 2.912 | 1.986 / 2.479 / 3.081 / 3.431 |
| gru_v8p2z11a (sub-20261203) | 3.6893 / −0.15 | 2.8637 / 0.06 | 2.757 | 2.971 | 2.077 / 2.578 / 3.231 / 3.569 |

Paired zw80 − MossFormerGAN on G_unseen3_test: +0.438 (z 22.3). MossFormerGAN keeps far more residual-noise SNR
(12.9 dB vs 0.6 dB), the PESQ-vs-SNR trade-off noted for our rms_norm/PESQ-loss models.

### Calibration (hidden scores and offsets: docs/leaderboard.md, "Calibration")
- hidden − set, G_unseen3_test: zw80 +0.349, MossFormerGAN +0.462, difference +0.114.
- hidden − set, validation: zw80 −0.546, MossFormerGAN −0.366, difference +0.180.
- **Not consistent with one shared offset.** The hidden test shrinks the gap between the two models: 0.324 on the
  hidden test vs 0.438 on G_unseen3_test and 0.504 on validation. G_unseen3_test is closer than validation (offset
  mismatch 0.11 vs 0.18) but still overstates model differences by about a third; MossFormerGAN loses less on the
  hidden set than on G_unseen3_test. Two points cannot separate a scale from a set-specific effect (e.g. the hidden
  noise being closer to MossFormerGAN's training data), so read the hidden effect of a model change on our sets as
  roughly 0.6–0.75 × the set delta, not as a fixed offset.
- G_unseen_test (zw80 offset −0.080) stays the closest absolute predictor for our own models; it could not be checked
  with MossFormerGAN (likely in its training data).
- **Update 2026-12-07 (third point, z11a hidden 3.2910):** see the three-point table in docs/leaderboard.md
  ("Calibration"). Within our family (zw80 → z11a) the hidden gain was ~1.65 × the G_unseen3_test gain; across families
  (MossFormerGAN → zw80) ~0.74 ×. The 0.74 × used by the round-2 rules is therefore a conservative estimate for GRU-family
  changes.

## A4: high-frequency shelf on z11a outputs (inference only)

- **Option:** `gru_mask` params `hf_shelf_db` / `hf_shelf_hz` (src/nrc/methods/gru_mask.py `apply_hf_shelf`): a
  257-tap linear-phase FIR (scipy firwin2, Hann), applied zero-phase (`np.convolve(mode="same")`, symmetric taps), 0 dB
  below f0 − 500 Hz, raised-cosine (in dB) to the full gain at f0 and above; applied to the model output before the
  rms_norm peak cap; length and level otherwise unchanged. Default `hf_shelf_db = 0` returns the output untouched
  (bit-identical; tests/test_r2_ideas.py, 2 tests pass). Configs: configs/dl/gru_v8p2z11a_hs{35,50}_{3,6,10}.yaml.
- **Dev selection** (rule fixed before scoring: the highest pooled paired delta on gen_unseen_dev + gen_unseen2_dev +
  gen_unseen3_dev + gen_multi_dev, 1148 files; none if ≤ 0). Shelf applied to cached z11a 16-bit outputs
  (scripts/enhance.py → `scripts/gen/r2_a4_shelf.py apply`), scored with `eval.py --from-outputs`; z11a cached base:
  unseen_dev 3.1941, unseen2_dev 2.9004, unseen3_dev 2.7362, multi_dev 2.7624 (logs/r2_ideas/a4_dev.txt).

| shelf | pooled dev Δ (z) | unseen_dev | unseen2_dev | unseen3_dev | multi_dev |
|---|---|---|---|---|---|
| −3 dB ≥ 3.5 kHz | −0.0100 (−12.8) | −0.0129 | −0.0118 | −0.0070 | −0.0072 |
| −6 dB ≥ 3.5 kHz | −0.0306 (−18.8) | −0.0393 | −0.0354 | −0.0205 | −0.0237 |
| −10 dB ≥ 3.5 kHz | −0.0731 (−31.1) | −0.0924 | −0.0743 | −0.0576 | −0.0628 |
| −3 dB ≥ 5 kHz | −0.0038 (−6.2) | −0.0055 | −0.0045 | −0.0014 | −0.0037 |
| −6 dB ≥ 5 kHz | −0.0144 (−12.5) | −0.0195 | −0.0164 | −0.0081 | −0.0126 |
| −10 dB ≥ 5 kHz | −0.0344 (−21.5) | −0.0439 | −0.0374 | −0.0254 | −0.0276 |

- **Result: no setting is picked; the gate was not run.** Every setting loses on every dev set, monotonically in the
  cut depth and more with the lower corner. PESQ-WB rewards z11a's high band as it is; attenuating it removes speech
  energy that the model already estimates well. SNR is unchanged to 0.001 dB (the band holds little energy).
  Not promoted; the option stays off (default) and is kept only for the record.
- CPU: shelf filtering is < 1 ms per file; dev cost was z11a caching (~6 min) + 28 eval.py runs (~55 min).

## Files
scripts/gen/ext_infer.py (mossformergan backend, `--max-files`, memory check), configs/gen/ext_mossformergan.yaml,
scripts/gen/r2_a4_shelf.py, configs/dl/gru_v8p2z11a_hs*.yaml, src/nrc/methods/gru_mask.py, tests/test_r2_ideas.py,
scripts/enhance.py (fix: derived splits read from their own folder), results/perfile/gru_v8p2z11a/val_remix.csv.
Outputs (git-ignored): outputs/ext_mossformergan/{validation,gen_unseen3_test} (+ 15 unscored gen_unseen_test files from
the stopped run), outputs/gru_v8p2z11a/<dev sets>, outputs/gru_v8p2z11a_hs*/.
