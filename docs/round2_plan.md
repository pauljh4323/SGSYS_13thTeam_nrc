# Round 2 (deep learning) plan

Plan only; no round-2 code lives on `main` until round 1 is closed. Round 2 starts 2026-11-18 KST; rules not yet announced.

## DL assets on branch dl-main (do not modify before round 2)

| item | value |
|---|---|
| lineage | gru_v1 -> v2b -> v3b -> v4b -> v5b (BiGRU magnitude mask, `gru_mask`) |
| best | gru_v5b_off |
| val PESQ | 2.6962 (0/5/10/15 dB: 1.953 / 2.410 / 2.702 / 3.083) |
| val_remix PESQ | 2.5170 |
| size | 2.37M parameters, 9.5 MB weights |
| runtime | CPU ~25-90 s for 164 validation files (torch CPU) |
| training | from scratch on the train split only (no pretrained models, no external data), Colab T4 |
| losses | compressed magnitude (cmag) + multi-resolution STFT + SI-SDR |
| augmentation | mixture gain augmentation |

How it was validated: validation split for selection, held-out val_remix gate, input-level probe (robustness to input
gain), and the end-to-end check (main.py outputs re-scored, local + fresh clone bit-identical, sr/channels/length kept).

## Status 2026-11-12: port done on branch r2-prep (tag r2-ready)

Done ahead of the round-1 close on a separate branch `r2-prep` (from main at dsp-v7, 65891f1; main and dl-main untouched):
- Inference-only port from dl-main (verbatim): `src/nrc/models/`, `src/nrc/methods/gru_mask.py` (registered),
  `configs/dl/gru_v5b_off.yaml`, `weights/gru_v5b.pt` (blob 87799003). Training code stays on dl-main.
- `configs/submission.yaml` = gru_v5b_off; `requirements.txt` + `torch==2.14.1` (CPU extra index).
- `scripts/e2e_check.py`: `ROUND` setting (`--round` override): 1 = classical allow-list + torch-free probe, 2 = classical + gru_mask.
- Code commit 32a68f8: selfcheck OK; e2e PASSED with ROUND 2 (local, fresh clone, other cwd, fresh pip venv with torch CPU:
  pip install ~193 s, ~801 MB; all bit-identical). main.py val PESQ 2.6962 / SNR 16.81 dB, val_remix 2.5170 / 15.45 dB
  (identical to dl-main); main.py 164 files 18.5-32.1 s CPU.
- README section "2차 챌린지 (준비 중)" on r2-prep.

Still depends on the round-2 notice: every open question below; whether r2-prep is submitted as is or rebased as
`r2-main` from `round1-final` (branch plan step 2); main's e2e_check stays classical-only (no ROUND setting) until round 1 closes;
and whether README / submissions.md need a round-2 submission row (only after the team confirms a submission).

## Status 2026-12-09: r2-prep submission -> P2 (z11a + MP-SENet DNS + ZipEnhancer -> PESQ fusion post-filter; tag r2-ready moved)
- P2 = exp/r2-post 093589c: a 171k-parameter CNN fuses, per STFT bin, z11a + rms_norm with two public pretrained enhancers
  (MP-SENet DNS checkpoint @ 89932cf, MIT; ZipEnhancer from modelscope 1.20.1, Apache-2.0) and applies a gain, trained with a
  PESQ loss (docs/exp_r2_post.md, docs/external_data.md).
- Gate vs z11a (fixed before the results, primary = G_unseen3_test, z >= 2.5): G_unseen3_test +0.280 (z 26.2), pooled 4 test
  sets +0.300 (z 52.2), validation +0.154, val_remix +0.170, G_low +0.260, level probe flat.
- Promotion via promote/r2-post-p2: models vendored as plain PyTorch under src/nrc/ext/ (no modelscope), plain state_dict
  weights (bit-identical tensors, weights_only load, each < 50 MB); vendoring check on 112/164 validation files (ZipEnhancer
  bit-identical, MP-SENet <= 1 LSB, P2 PESQ -0.0002); G_unseen3_test not re-checked.
- e2e (fresh clone + fresh venv torch 2.15.0, all 164 files): PASS 1-8; main.py validation 3.8430 / -0.02 dB.
- CPU: 27.9 s/file (MP-SENet 16.9, ZipEnhancer 9.9) on an i5-1240P at ~1.4 GHz -> ~3.7 h for 483 files, beyond the former
  1.5 h target; documented as a measurement instead. Fallback `main.py --z11a-only` (z11a alone, ~2 min).

## Status 2026-12-03: r2-prep submission -> gru_v8p2z11a (z10a + synthetic noise + noise shape randomisation) + rms_norm (tag r2-ready moved)
- gru_v8p2z11a = gru_v8p2z10a fine-tuned with the same recipe plus two noise-side augmentations (ideas from the
  team-internal CJY-noise-reduction branch, our code src/nrc/data/synth.py on exp/r2-aug): synthetic noise source
  p_syn 0.15 and noise spectral-shape randomisation p_shape 0.5; seed 17. Best epoch 62, early stop 102 (sel 3.1359 vs
  3.1233 at epoch 0). Same architecture and inference path as z10a (9,202,965 params, 35.1 MiB).
- Rule as revised 2026-12-02, with the primary bar raised to z >= 2.5 for imported ideas (fixed before the results).
- vs z10a (paired, eval.py rows b11e334 / 5c6fef4 on exp/r2-aug; docs/exp_r2_ext.md tenth batch):
  - pooled primary (820): +0.0177 ± 0.0037 (z 4.8); G_unseen_test +0.022 (z 4.2), G_unseen2_test +0.013 (z 2.2),
    G_multi_test +0.019 (z 1.9); G_low −0.010 (z −1.1);
  - validation 3.6893 (−0.003), val_remix 3.5459 (−0.003); probe 3.689 at all four levels; floor vs z3e: pass.
  - z11b (synthetic babble, seed 18): failed on dev (best sel 3.1060 < 3.1233 at epoch 6, declining), no test evals.
    No WiSE-FT blend was needed.
- Promotion via promote/r2-v8p2z11a brings weights/gru_v8p2z11a.pt, configs/dl/gru_v8p2z11a.yaml and the CJY entries of
  docs/external_data.md / docs/references.md. Fallbacks: gru_v8p2z10a and gru_v5b.

## Status 2026-12-02: r2-prep submission -> gru_v8p2z10a (z9b + 6-corpus external noise, share 0.6) + rms_norm (tag r2-ready moved)
- Rule revised before the z10 results (CLAUDE.md): primary = pooled paired delta vs the candidate over G_unseen_test +
  G_unseen2_test + G_multi_test (820) > 0, z >= 2 (the hidden set is all unseen noise); G_low becomes a secondary guard
  (>= -0.03); validation / val_remix bounds and the floor vs z3e unchanged.
- gru_v8p2z10a = gru_v8p2z9b fine-tuned with the same recipe on nrc_ext_z10 (DEMAND / ESC-50 / MUSAN + WHAM! /
  UrbanSound8K / FSD50K-eval train_pool, external noise share 0.6, corpus uniform), seed 15; selection adds
  gen_unseen2_dev. Best epoch 202, early stop 242 (sel 3.1233 vs 3.0853 at epoch 0). Same architecture (9,202,965 params,
  35.1 MiB). Inference code unchanged.
- vs z9b (paired, eval.py rows b9310fe on exp/r2-ext):
  - pooled primary (820): +0.0459 ± 0.0040 (z 11.3); G_unseen_test +0.041 (z 6.2), G_unseen2_test +0.051 (z 8.3; WHAM!
    +0.062), G_multi_test +0.045 (z 4.9); G_low +0.036 (z 3.4);
  - validation 3.6920 (+0.010), val_remix 3.5492 (+0.015); probe 3.692 at all four levels; SNR 0.55 -> -0.01 dB (auxiliary).
  - cumulative floor vs z3e: pass.
  - z10b (share 0.8, seed 16): pooled +0.0409 (z 9.6), passes every condition, lower pooled mean (3.0774 vs 3.0823).
    No WiSE-FT blend was needed.
- Promotion via promote/r2-v8p2z10a brings weights/gru_v8p2z10a.pt, configs/dl/gru_v8p2z10a.yaml and the z10 entries of
  docs/external_data.md / docs/references.md. CPU: same speed as z9b (logs/cpu_time_r2_v8p2z10.log). Fallbacks:
  gru_v8p2z9b and gru_v5b.

## Status 2026-12-01: r2-prep submission -> gru_v8p2z9b (z8w + polar complex mask, phase + gain heads) + rms_norm (tag r2-ready moved)
- gru_v8p2z9b = gru_v8p2z8w with two zero-initialised heads (out_phase, out_gain: Linear(2H -> F)) giving the polar mask
  M = m * g * exp(j phi), phi = pi tanh(.), g = 1 + 0.5 tanh(.) in (0.5, 1.5); function-preserving at init (max |diff| 0 on
  20 val files). Trained with z8w's recipe (ext_mix, lr 5e-5, seed 14, no EMA); best epoch 106, early stop 146
  (sel 3.1688 vs 3.1202 at epoch 0). 9,202,965 params, 35.1 MiB (< 50 MB, plain commit).
- vs z8w (paired, eval.py rows 428c67f):
  - pooled gen test (820): +0.0292 ± 0.0057 (z 5.2); G_unseen_test +0.044 (z 5.3), G_multi_test +0.046 (z 4.2), G_low +0.007 (z 0.7);
  - validation 3.6819 (+0.0511); val_remix 3.5346 (+0.0444); probe 3.682 at all four levels; SNR 0.94 -> 0.55 dB (auxiliary).
  - cumulative floor vs z3e (validation >= 3.60, val_remix >= 3.46): pass.
  - z9a (phase head only, seed 13): pooled +0.0100 (z 2.35), passes every condition but is below z9b on every set.
    No WiSE-FT blend was needed (both pass every condition).
- Promotion via promote/r2-v8p2z9b brings weights/gru_v8p2z9b.pt, configs/dl/gru_v8p2z9b.yaml and exp/r2-ext's
  src/nrc/models/gru_mask.py (mask_type crm / polar + polar_gain options, default off; MAX_PARAMS 9M -> 10M; z8w output
  unchanged, max |diff| 0). CPU: main.py 164 val files 99.0 / 103.9 s vs z8w 96.9 / 96.0 s in the same battery-powered
  session (~5 % slower; ~37 s expected on AC). Fallbacks: gru_v8p2z8w and gru_v5b.

## Status 2026-11-30 (2): r2-prep submission -> gru_v8p2z8w (z7w widened to BiGRU H 512 + ext_mix) + rms_norm (tag r2-ready moved)
- gru_v8p2z8w = gru_v8p2z7w widened H 384 -> 512 (scripts/widen_gru.py --seed 11; function-preserving, max |diff| 2.46e-7 on
  20 val files), then trained with z7w's recipe (ext_mix, lr 5e-5, seed 11, no EMA); best epoch 72, early stop 112
  (sel 3.1202 vs 3.0993 at epoch 0). 8,676,115 params, 33.1 MiB (< 50 MB, plain commit).
- vs z7w (paired, eval.py rows 3ac16b9):
  - pooled gen test (820): +0.0100 ± 0.0033 (z 3.1); G_unseen_test +0.006 (z 1.2), G_multi_test +0.025 (z 3.8), G_low +0.007 (z 1.2);
  - validation 3.6309 (+0.0107); val_remix 3.4902 (+0.0082); probe 3.631 at all four levels.
  - cumulative floor vs z3e (validation >= 3.60, val_remix >= 3.46): pass.
  - z8c (H 384, challenge-noise share 0.6, SNR U[-15, 15] dB, seed 12): pooled -0.0110 (z -3.0), fails the primary; its
    selection metric never beat epoch 0 (best epoch 6, 3.0970). No WiSE-FT blend was needed (z8w passes every condition).
- Promotion via promote/r2-v8p2z8w brings weights/gru_v8p2z8w.pt and configs/dl/gru_v8p2z8w.yaml; the only code change is
  GRUMask.MAX_PARAMS 6M -> 9M. CPU: main.py 164 val files 34.1 / 35.1 s (z7w 28.4 / 27.7 s, same session).
  Fallbacks: gru_v8p2z7w and gru_v5b.

## Status 2026-11-30: r2-prep submission -> gru_v8p2z7w (zw80 widened to BiGRU H 384 + ext_mix) + rms_norm (tag r2-ready moved)
- gru_v8p2z7w = gru_v8p2zw80 widened H 256 -> 384 (Net2Net-style, function-preserving: max |diff| 2.8e-7 on 20 val files;
  scripts/widen_gru.py on exp/r2-ext), then trained with z6a's ext_mix recipe (lr 5e-5, seed 10, no EMA); best epoch 148,
  early stop 188. 5,033,363 params, 19.2 MiB. Width control gru_v8p2z7 (H 256, seed 9) plateaued at epoch 24.
- vs zw80 (paired, eval.py rows a531f94):
  - pooled gen test (820): +0.0214 ± 0.0040 (z 5.4); G_unseen_test +0.044 (z 6.8), G_multi_test +0.042 (z 5.1), G_low -0.011;
  - validation 3.6202 (-0.0191); val_remix 3.4820 (-0.0087); probe 3.620 at all four levels.
  - z7 (H 256): pooled -0.0007 (z -0.2), fails the primary. No WiSE-FT blend was needed (z7w passes every condition).
- All four round-2 conditions pass (docs/exp_r2_ext.md on exp/r2-ext). Promotion via promote/r2-v8p2z7w brings
  weights/gru_v8p2z7w.pt and configs/dl/gru_v8p2z7w.yaml; the only code change is GRUMask.MAX_PARAMS 5M -> 6M (the
  width already comes from the checkpoint's model_cfg). Fallbacks: gru_v8p2zw80 and gru_v5b.
- Capacity, not training time, explains the gain: the H 256 control on the same data and budget gave nothing.

## Status 2026-11-29: r2-prep submission -> gru_v8p2zw80 (WiSE-FT blend of z3e and z6a) + rms_norm (tag r2-ready moved)
- gru_v8p2zw80 = 0.2 * gru_v8p2z3e + 0.8 * gru_v8p2z6a over every float tensor (WiSE-FT, Wortsman et al. 2022;
  scripts/wise_ft.py; no training). gru_v8p2z6a is z3e continued for 300 epochs on external data (LibriSpeech
  train-clean-100 subset clean p 0.5, DEMAND/ESC-50/MUSAN train_pool noise p 0.6; docs/external_data.md).
- z6a alone passed the primary rule (+0.233, z 15.8) but failed validation (-0.035) and val_remix (-0.027).
- Alpha was chosen on validation and gen_*_dev only, by a rule fixed before the sweep: the highest dev mean among the
  alphas with validation delta >= -0.02. That gave alpha 0.8 (all of 0.2-0.8 qualified).
- vs z3e:
  - pooled gen test (820): +0.2334 ± 0.0138 (z 16.9);
  - validation 3.6393 (-0.0141);
  - val_remix 3.4907 (-0.0054);
  - G_low -0.0051;
  - probe 3.639 at all four levels.
- All four round-2 conditions pass (docs/exp_r2_ext.md on exp/r2-ext). The promotion came via promote/r2-v8p2zw80,
  with no inference-code change. It brings weights/gru_v8p2zw80.pt, weights/gru_v8p2z6a.pt, their configs,
  scripts/wise_ft.py and docs/external_data.md. The fallbacks are gru_v8p2z3e and gru_v5b.
- The trade-off is deliberate. The hidden test includes unseen noise types, and this blend keeps z6a's unseen-noise
  gain while staying within 0.015 of z3e on the challenge distribution.

## Status 2026-11-25 (later): r2-prep submission -> gru_v8p2z3e + level mode rms_norm (tag r2-ready moved)

- gru_v8p2z3e continues gru_v8p2z3d with the same loss, full dynamic mixing and train-time rms_norm (weights only,
  fresh Adam 5e-5, 200 epochs max, patience 30, seed 3). The clean-side augmentation is stronger again:
  - Speed perturbation p 0.8, factor U[0.80, 1.20] (z3d: p 0.7, U[0.85, 1.15]).
  - Random EQ p 0.8, gains U[-12, +12] dB (z3d: p 0.7, +-9 dB); same shelf corners, RMS kept.
  - Early stop at epoch 134; best epoch 104. Train64-val gap 0.33 (z3d 0.37).
- eval.py at 3905f80 (exp/r2-dmix, 16-bit, --jobs 1): val PESQ 3.6534 / SNR 1.21 dB, val_remix 3.4961 / 1.15 dB.
  - Paired d vs gru_v8p2z3d + rms_norm: val +0.0174 (z 5.2), val_remix +0.0093 (z 3.1).
  - Probe -30/-20/-10/0 dB: 3.653 each (floor 3.616).
  - The top-5 noise types are > 0 on both sets. All 5 speakers are > 0 on validation; on val_remix the only negative
    is speaker015 (-0.009, within 1 SE).
  - Sibling gru_v8p2z4w (z3d Net2Net-widened to BiGRU H 384, z3d augmentation, seed 4) also passed: val 3.6455,
    val_remix +0.0120 (z 3.9). It has the lower val, so it is not promoted and stays on exp/r2-dmix.
    Its val_remix lead over z3e (+0.0027) is within one paired SE.
- main.py outputs: validation 3.6534 at a1e5b9a (e2e PASSED ROUND 2: fresh pip venv torch 2.15.0+cpu, bit-identical,
  torch_pesq/torchaudio not importable, flat output/); val_remix 3.4961 at 8946e08.
- Round-2 rule passed (docs/exp_r2_dmix.md, exp/r2-dmix). The promotion brings weights/gru_v8p2z3e.pt and
  configs/dl/gru_v8p2z3e.yaml, with no inference-code change.
- Fallbacks: gru_v8p2z3d + rms_norm (configs/dl/gru_v8p2z3d.yaml), gru_v8p2z3b + rms_norm (configs/dl/gru_v8p2z3b.yaml)
  and gru_v5b (configs/dl/gru_v5b_off.yaml).
- main.py CPU time on AC power, dev env, 164 validation files: median 33.2 s over 5 runs (25.5-44.9 s;
  logs/cpu_time_r2_v8p2z3e.log). Fresh venv 24.6 s; val_remix 59.4 s.

## Status 2026-11-25: r2-prep submission -> gru_v8p2z3d + level mode rms_norm (tag r2-ready moved)

- gru_v8p2z3d continues gru_v8p2z3b with the same loss, full dynamic mixing and train-time rms_norm (weights only,
  fresh Adam 5e-5, 200 epochs max, patience 30, seed 2). The clean-side augmentation is stronger:
  - Speed perturbation p 0.7, factor U[0.85, 1.15] (z3b: p 0.5, U[0.9, 1.1]).
  - Random EQ p 0.7, gains U[-9, +9] dB (z3b: p 0.5, +-6 dB); same shelf corners, RMS kept.
  - Early stop at epoch 169; best epoch 139. Train64-val gap 0.37 (z3b 0.40).
- eval.py at 9f321a6 (exp/r2-dmix, 16-bit, --jobs 1): val PESQ 3.6359 / SNR 1.24 dB, val_remix 3.4868 / 1.19 dB.
  - Paired d vs gru_v8p2z3b + rms_norm: val +0.0296 (z 4.7), val_remix +0.0240 (z 7.2).
  - Probe -30/-20/-10/0 dB: 3.636 each (floor 3.586).
  - All 5 validation speakers and the top-5 noise types are >= 0 on both sets (smallest: aircraft_cockpit
    +0.000 on val, within 1 SE).
  - Sibling gru_v8p2z3c (continue z3b, same augmentation, seed 1) also passed: val 3.6136, val_remix +0.0077 (z 4.1).
    It has the lower val, so it is not promoted.
- main.py outputs at 609785a: validation 3.6359 (e2e PASSED ROUND 2: fresh pip venv torch 2.15.0+cpu, bit-identical,
  torch_pesq not importable, flat output/); val_remix 3.4868.
- Round-2 rule passed (docs/exp_r2_dmix.md, exp/r2-dmix). The promotion brings weights/gru_v8p2z3d.pt and
  configs/dl/gru_v8p2z3d.yaml, with no inference-code change.
- Fallbacks: gru_v8p2z3b + rms_norm (configs/dl/gru_v8p2z3b.yaml), gru_v8p2z2 + rms_norm (configs/dl/gru_v8p2z2.yaml)
  and gru_v5b (configs/dl/gru_v5b_off.yaml).
- main.py CPU time: 17.7 s on validation in the fresh venv, 26.1 s in the dev env, 47.3 s on val_remix.

## Status 2026-11-24: r2-prep submission -> gru_v8p2z3b + level mode rms_norm (tag r2-ready moved)

- gru_v8p2z3b continues gru_v8p2z2 with the same loss, full dynamic mixing and train-time rms_norm (weights only, fresh
  Adam 5e-5, 200 epochs max, patience 30). It adds clean-side (speaker) augmentation before mixing; the target is the
  augmented clean:
  - Speed perturbation (Ko et al. 2015): p 0.5, factor U[0.9, 1.1], anti-aliased polyphase resampling, cropped or
    padded back to the length.
  - Random EQ: p 0.5, RBJ low-shelf (corner U[150, 500] Hz) + high-shelf (corner U[2, 5] kHz), gains U[-6, +6] dB,
    RMS kept.
  - Ran all 200 epochs (no early stop); best epoch 179, still rising slowly. Train64-val gap 0.40 (z2 0.48).
- eval.py at 798ee67 (exp/r2-dmix, 16-bit, --jobs 1): val PESQ 3.6063 / SNR 1.28 dB, val_remix 3.4628 / 1.23 dB.
  - Paired d vs gru_v8p2z2 + rms_norm: val +0.0612 (z 11.8), val_remix +0.0562 (z 11.9).
  - Probe -30/-20/-10/0 dB: 3.606 each (floor 3.525).
  - All 5 validation speakers and the top-5 noise types gain on both sets (smallest: speaker040 on val_remix +0.025).
  - Sibling gru_v8p2z3a (speed only) also passed: val 3.5828, val_remix +0.0306 (z 8.8). It has the lower val, so it
    is not promoted.
- main.py outputs: validation 3.6063 at fa36ee6 (e2e PASSED ROUND 2: fresh pip venv torch 2.15.0+cpu, bit-identical,
  torch_pesq not importable, flat output/); val_remix 3.4628 at ccc60ca.
- Round-2 rule passed (docs/exp_r2_dmix.md, exp/r2-dmix). The promotion brings weights/gru_v8p2z3b.pt and
  configs/dl/gru_v8p2z3b.yaml, with no inference-code change. The augmentation code (src/nrc/data/remix.py p_speed,
  p_eq) stays on exp/r2-dmix.
- Fallbacks: gru_v8p2z2 + rms_norm (configs/dl/gru_v8p2z2.yaml), gru_v8p2y + rms_norm (configs/dl/gru_v8p2y_rmsn.yaml)
  and gru_v5b (configs/dl/gru_v5b_off.yaml).
- main.py CPU time today: 58.3 s on validation in the fresh venv (179.6 s on val_remix in the dev env). The host was
  under load; the same architecture took 18.1 s on 2026-11-23.

## Status 2026-11-23 (3): r2-prep submission -> gru_v8p2z2 + level mode rms_norm (tag r2-ready moved)

- gru_v8p2z2 continues gru_v8p2y with the same loss (fresh Adam 5e-5, 200 epochs max, patience 30) and changes the data:
  - Train-time rms_norm: the same g = 0.079130 / rms(noisy) as at inference, applied to noisy and clean. The gain
    augmentation is off.
  - Full dynamic mixing (Zeghidour & Grangier 2021): every sample is a random train clean plus the noise of another
    random train file. With p 0.2 a second noise is added. SNR U[-5, 20] dB.
  - Early stop at epoch 147; best epoch 117. Train64-val gap 0.48 (v8p2y 0.56).
- eval.py at a3e0005 (exp/r2-dmix, 16-bit, --jobs 1): val PESQ 3.5452 / SNR 1.35 dB, val_remix 3.4065 / 1.29 dB.
  - Paired d vs gru_v8p2y + rms_norm: val +0.0375 (z 6.5), val_remix +0.0432 (z 11.1).
  - Probe -30/-20/-10/0 dB: 3.545 each (floor 3.488).
  - Sibling gru_v8p2z1 (train-time rms_norm only) also passed: val 3.5215, val_remix +0.0210 (z 7.3). It has the lower
    val, so it is not promoted.
- main.py outputs: validation 3.5452 at c00b1a8 (e2e PASSED ROUND 2: fresh pip venv torch 2.15.0+cpu, bit-identical,
  torch_pesq not importable, flat output/); val_remix 3.4065 at 30ed53d.
- Round-2 rule passed (docs/exp_r2_dmix.md, exp/r2-dmix). The promotion brings weights/gru_v8p2z2.pt and
  configs/dl/gru_v8p2z2.yaml, with no inference-code change. The training code (src/nrc/data/remix.py p_dm,
  rms_norm_target) stays on exp/r2-dmix.
- Fallbacks: gru_v8p2y + rms_norm (configs/dl/gru_v8p2y_rmsn.yaml), gru_v8p2x + rms_norm (configs/dl/gru_v8p2x_rmsn.yaml)
  and gru_v5b (configs/dl/gru_v5b_off.yaml).

## Status 2026-11-23 (2): r2-prep submission -> gru_v8p2y + level mode rms_norm (tag r2-ready moved)

- gru_v8p2y continues gru_v8p2x with the same loss (fresh Adam 5e-5, 200 epochs max, patience 30). Only the input gain
  augmentation changed: one U[-40, +6] dB gain on every sample, original pairs included. Early stop at epoch 183; best 153.
- eval.py at 2c2ba06 (16-bit, --jobs 1): with rms_norm, val PESQ 3.5077 / SNR 1.88 dB, val_remix 3.3633 / 1.79 dB.
  - Paired d vs gru_v8p2x + rms_norm: val +0.0210 (z 5.6), val_remix +0.0180 (z 5.7). Positive at every SNR on both sets.
  - Probe -30/-20/-10/0 dB: 3.508 each (floor 3.467).
  - Level norm OFF: 2.607/3.181/3.449/3.508. The wider augmentation did not make the model level-robust; rms_norm stays.
- Round-2 rule passed (docs/exp_r2_dpesq.md, exp/r2-dpesq). The promotion brings weights/gru_v8p2y.pt and
  configs/dl/gru_v8p2y{,_rmsn}.yaml; no code change.
- Fallbacks: gru_v8p2x + rms_norm (configs/dl/gru_v8p2x_rmsn.yaml), gru_v8p2 (configs/dl/gru_v8p2.yaml) and gru_v5b
  (configs/dl/gru_v5b_off.yaml).

## Status 2026-11-23: r2-prep submission -> gru_v8p2x + level mode rms_norm (tag r2-ready moved)

- gru_v8p2x continues gru_v8p2 with the same loss. It starts from the v8p2 weights with a fresh Adam 5e-5 and runs
  200 epochs (best 194). Branch exp/r2-dpesq.
- Level mode rms_norm (new in src/nrc/methods/gru_mask.py):
  - g = target_rms / max(rms(noisy), 1e-6), over the whole file. The model runs on g * noisy.
  - The output stays at that level (no inverse gain). If its peak is above 0.99, the whole output is scaled to 0.99.
  - target_rms 0.079130 (-22.03 dBFS) is the train noisy median (scripts/rms_target.py).
  - With level norm off, the output is bit-identical to before.
- eval.py at c9a25c7: val PESQ 3.4867 / SNR 2.24 dB, val_remix 3.3453 / 2.09 dB.
  - Paired d vs gru_v8p2: val +0.0884 (z 8.7), val_remix +0.1075 (z 11.9).
  - Probe -30/-20/-10/0 dB: 3.487 each. The input is level-invariant; v8p2x OFF scores 2.640 at -30 dB.
  - main.py outputs at 4b6ca11 give the same numbers. e2e passes for round 2 (fresh torch 2.15.0 venv, bit-identical).
- Round-2 rule over 9 model x level pairs (v8p2/v8p3/v8p2x x OFF/lnrb/rms_norm): v8p3 lnrb, v8p3 rms_norm and v8p2x
  rms_norm pass. v8p2x rms_norm has the highest val PESQ. Details are in docs/exp_r2_dpesq.md (exp/r2-dpesq).
- The promotion brings weights/gru_v8p2x.pt, configs/dl/gru_v8p2x{,_rmsn}.yaml, the rms_norm code and scripts/rms_target.py.
- Fallbacks: gru_v8p2 (configs/dl/gru_v8p2.yaml) and gru_v5b (configs/dl/gru_v5b_off.yaml).
- Still training on Colab: gru_v8p2y (continues v8p2x with input gain U[-40, +6] dB on every sample). Promote it only if it
  passes the same rule and beats gru_v8p2x + rms_norm.

## Status 2026-11-22: r2-prep submission -> gru_v8p2 (differentiable-PESQ fine-tune; tag r2-ready moved)

- gru_v8p2 = gru_v5b fine-tuned on Colab (branch exp/r2-dpesq, docs/exp_r2_dpesq.md) with
  0.2 cmag + 0.32 torch-pesq PesqLoss (torchaudio pieces replaced by src/nrc/tpesq.py). Adam 5e-5, seed 0, best epoch 99 of 100.
- eval.py (exp/r2-dpesq): val PESQ 3.3983 / SNR 4.48 dB, val_remix 3.2378 / 4.31 dB. Paired d vs gru_v5b: val +0.702 (z 27.0),
  val_remix +0.721 (z 35.1). Probe -30/-20/-10/0 dB: 2.736/3.203/3.378/3.398. Round-2 rule PASS; highest val PESQ of v8p1/p2/p3.
- SNR is deliberately traded for PESQ (objective is PESQ-WB only): 16.81 -> 4.48 dB.
- Level norm ON (range_boost, gru_v8p2_lnrb): val +0.0005, val_remix +0.0005, -30 dB probe +0.064 (< 0.1 adoption bar). Kept OFF.
- Promotion brings only weights/gru_v8p2.pt and configs. Inference code is unchanged; the r2-prep code reproduces the exp-branch
  outputs bit for bit. torch-pesq, torchaudio and src/nrc/tpesq.py stay training-only: they are not in requirements.txt, and
  e2e (d) checks that they cannot be imported.
- Fallback: gru_v5b (configs/dl/gru_v5b_off.yaml, weights/gru_v5b.pt).
- (2026-11-22) Still training on Colab then: gru_v8p3 (resume) and gru_v8p2x; both evaluated 2026-11-23 (above).

## Open questions (confirm from the round-2 notice)

- Are pretrained models allowed?
- Is external data allowed?
- Limits on weight file size and on inference runtime?
- Is a GPU available at evaluation, or CPU only?
- Constraints on requirements.txt (torch allowed, version pins, install size)?

## Branch plan

1. After 2026-11-17 23:59 KST: tag `main` as `round1-final`.
2. Create branch `r2-main` from `round1-final`.
3. Port from `dl-main` onto `r2-main`'s current infrastructure: the `gru_mask` model/method code and the gru_v5b weights,
   wired into the requirements split, e2e/compliance checks, report_val and plot_spectrograms.
4. requirements.txt adds pinned torch (CPU build); dev-only tools stay in requirements-dev.txt.
5. The CLASSICAL_METHODS check becomes an allow-list of round-2 methods.
6. First round-2 submission = gru_v5b, as early as possible (after e2e PASS incl. fresh clone + fresh venv).

## Candidate improvements (decide after the first round-2 submission)

- Model soup (weight averaging) across the v3b -> v5b lineage.
- Complex / phase-aware masking instead of magnitude-only.
- Larger model within the CPU runtime budget.
- Hybrid with the classical front-end (e.g. dsp-v4 high-pass / noise estimate as input features or pre-stage).
