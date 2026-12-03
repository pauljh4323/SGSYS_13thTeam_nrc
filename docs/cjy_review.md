# Review of the teammate branch CJY-noise-reduction (reference only, no ensemble)

**Author of the reviewed work: CHOI JUNYEONG (team 13).** Branch `CJY-noise-reduction` of the submission repo
(github.com/pauljh4323/sig_NalS_ANd_sYS_tem-team13-NoiseRC), tip e1ce987 (2026-12-02). Fetched read-only into
`refs/remotes/cjy/CJY-noise-reduction`; nothing was merged or cherry-picked into r2-prep, and the branch was not changed.
Their work was done with Claude as well (their HISTORY.md "AI 활용"). Credit for every idea marked "theirs" below goes to
the author. Status: 2026-12-02 (exp/r2-ext; results of our follow-ups are in docs/exp_r2_ext.md, last section).

## What they built
- **Generalisation eval sets** (`experiments/scripts/make_ood_eval*.py`; audio not committed, rebuilt from scripts):
  v1 DEMAND 8 environments + NOISEX-92 babble (SNR −5..15, dev/final halves); v2 FSD50K, 44 classes held out of
  training (SNR −10..20, 1/4 reverberant); **v3 16 synthetic noises** (white, pink, brown, violet, hum, beeps, siren,
  low/high band, AM pink, clicks, rain, speech-shaped, babble, music-like, engine; SNR −10..20, half reverberant);
  v4 WHAM! tt, UrbanSound8K, FSDnoisy18k test (Freesound IDs overlapping ESC-50 removed). Clean = challenge validation.
- **e32**: pretrained MP-SENet (DNS checkpoint) fine-tuned on challenge train + ESC-50 / NOISEX-92 / DEMAND train
  noise, speed perturbation, **synthetic babble** (3–8 other training utterances), SNR −5..20, PESQ auxiliary loss 0.2,
  EMA; inference with **time-shift TTA** (0/25/50/75-sample delays, batched, undone, averaged; `ensemble/mpsenet_infer.py`).
- **Ensemble** (`ensemble/main_ensemble.py`): e32 + our gru_v8p2zw80, 50:50 geometric mean of STFT magnitudes with
  e32's phase, plus a quiet-input boost (peak < 0.2 → scaled to 0.95 before inference).
- **Stress tests** (HISTORY §5; generator not committed): two noises, very low SNR, quiet input, clipping, 1 s noise,
  telephone band, real noise + tone; and an input-level sweep 0..−50 dB.

## Results as reported (their numbers; hypotheses for us, not re-measured)
| item | reported |
|---|---|
| e32 alone | val 3.429; v1 2.997, v2 3.141, v3 3.133, v4 3.003 |
| ensemble e32 + zw80 (5-set mean) | 3.277 vs e32 3.140 and BiGRU 3.177; +0.135..+0.193 over BiGRU on v2–v4, ≈ BiGRU on val / v1 |
| ensemble with z9b instead of zw80 | 3.248 (lower than with zw80, although z9b alone is higher) |
| time-shift TTA on e32 (val) | TTA 1 = 3.0629, 4 = 3.0792, 8 (with sign flip) = 3.0805 |
| weakest conditions | SNR −15..−10 dB and **tonal noise** |
| quiet-input fix (ensemble) | −50 dB: 1.42 → 3.01; val 3.6503 end to end |

They also corrected one of their own conclusions: "the BiGRU collapses on quiet input" was a measurement artefact
(BiGRU output scaled to e32's level before 16-bit quantisation); scored at its own level the BiGRU is flat (0 / −30 /
−50 dB: 2.968 / 2.971 / 2.952). This agrees with our level probe (z10a flat at −30..0 dB with rms_norm).

## Failed attempts (theirs)
| attempt | outcome |
|---|---|
| pretrained DNS MP-SENet as a third ensemble member | lower on every eval set |
| tone-peak post-filter (7 settings; notch persistent narrow peaks) | −0.10 .. −0.46 on every set |
| per-band (4 bands) ensemble weights, tuned on v2 + v3 | dev +0.002, all three confirmation sets lower |
| 40:60 weights | +0.006 mean, only on challenge-like noise; kept 50:50 |
| ensemble with z9b | 3.248 < 3.277 (zw80) |
Not tried: **noise spectral-shape randomisation** during training.

## What we adopt / skip
| item | decision | why |
|---|---|---|
| v3 synthetic-noise eval | **adopt** (information only) | covers tonal / coloured / impulsive noise our real-noise G sets sample sparsely; ported as `scripts/gen/make_v3_sets.py` (attribution header) → v3_dev 164, v3_test 328 |
| stress tests | **adopt** (information only) | our implementation of their 7 types (`scripts/gen/make_stress_set.py`, 7 × 40), real noise only from gen_test lists |
| time-shift TTA | **try**, gated | cheap, inference-only, no new weights; shifts spread over our hop (128) instead of 0–75; stricter gate (z ≥ 2.5) because the idea is imported |
| synthetic noise + spectral-shape randomisation | **try** in training (gru_v8p2z11a) | targets their weakest case (tonal) and their untried idea |
| synthetic babble | **try** in training (gru_v8p2z11b) | WHAM! (babble-like) is z10a's weakest corpus (2.785) |
| ensemble with e32 / MP-SENet weights | skip | brief: no ensemble; also third-party weights and 2 models at inference |
| tone-peak post-filter, per-band weights | skip | failed for them on every set |
| sign-flip TTA (8 copies) | skip | +0.001 for 2× time on their side |
| quiet-input boost | skip | rms_norm already normalises the input level; our probe is flat |
| their v1 / v2 / v4 sets | skip | overlap our G sets in corpora (DEMAND, FSD50K, WHAM!, US8K); v4 noise lists differ from our gen_test splits |

## Code taken
- `scripts/gen/make_v3_sets.py`: the 16 noise formulas and the reverb are theirs (unchanged); the set layout, the
  speaker exclusion for babble / speech-shaped noise, seeds, SNR schedule and manifest writer are ours.
- `scripts/gen/make_stress_set.py`: written from the description only (their generator is not in the branch).
- `src/nrc/methods/gru_mask.py` `tta_shifts`: our implementation of their idea.
- `src/nrc/data/synth.py` (exp/r2-aug): our implementation; ideas from their `_synth_segment`, `_shape`, `_babble_segment`.
Logged in docs/external_data.md (team-internal code, no new external data).

## Our follow-up results (2026-12-02; details in docs/exp_r2_ext.md)
- **Time-shift TTA (K = 2, picked on dev):** pooled primary +0.0035, z 1.81. This fails the imported-idea rule
  (z ≥ 2.5), so it is not promoted. The small gain they saw for MP-SENet does not carry over to our BiGRU mask model.
- **v3_test, z10a (z9b → z10a +0.086):**
  - Weakest: babble 2.53, rain 2.65, AM pink 2.76, low band 2.77, speech-shaped 2.78.
  - Tonal kinds are mid-table: hum 3.05, siren 3.01, beeps 3.94.
  - So our weak spot is speech-like / modulated noise rather than tonal noise.
- **Stress, z10a (+0.042 over z9b):**
  - Weakest: very low SNR 1.91, two noises 2.80.
  - Telephone band is the only regression (−0.015).
  - Quiet input is not a problem (3.37).
- **Training follow-ups on exp/r2-aug:** gru_v8p2z11a (synthetic noise + spectral-shape randomisation) and
  gru_v8p2z11b (synthetic babble), both continued from z10a on Colab.
  - Result 2026-12-03 (docs/exp_r2_ext.md, tenth batch): z11a passes the imported-idea rule (pooled primary +0.0177,
    z 4.8; validation −0.003, val_remix −0.003, G_low −0.010) and is promoted; z11b failed on dev (best selection
    3.1060 < z10a 3.1233 at epoch 6, declining after) and has no test evals.
