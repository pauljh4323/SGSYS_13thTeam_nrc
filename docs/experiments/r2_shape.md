# exp/r2-shape: fixed "PESQ shaping" post-filter on top of P2 (P3 = P2 + shaping)

Status: rule fixed 2026-12-10 before any shaping result (344b4f2). Result 2026-12-10: **NO-GO** (gate FAIL, pooled −0.273, z −57.6). Candidate stays P2 (tag sub-20261209, r2-ready 5ba0ca1).
Branch exp/r2-shape = r2-prep 7165ff6 + gen-split support in eval.py / io.py (from exp/r2-post). r2-prep and the submission
repo are not changed.

## Idea source
Team 4 public repo (MIT): a fixed, scipy-only filter after their enhancer. They report validation 3.412 -> 3.772 and unseen
3.372 -> 3.743 from the filter. These are hypotheses, not facts we re-measured. Their model never saw the task's train set, so
their tuning on train is close to held-out. Our P2 already ends in a PESQ-trained post-filter, so part of the effect may
already be captured. Our A4 (mild HF shelf -3..-10 dB above 3.5/5 kHz) was closed on 2026-12-05. This filter is much stronger:
a 400 Hz high-pass and about -25..-29 dB above 625-750 Hz.
Hypothesis: PESQ partly equalises linear filtering (the reference is equalised towards the degraded signal over a limited range).
A fixed filter would then cost little, while residual HF noise and artefacts drop.

## Filter (src/nrc/shape.py, own code)
STFT gain (scipy.signal.stft Hann 512 / 128): g(f) = max(1/sqrt(1 + (hp/f)^(2·6)), 10^(floor/20)), times an optional
8-band EQ (edges 0, 250, 500, 750, 1000, 1500, 2500, 4000, 8000 Hz, linear in log f between log band centres
sqrt(max(lo, 60)·hi)). Then a shelf: low = sosfiltfilt(butter(10, cut, low-pass)); y = low + 10^(-depth/20)·(y - low).
Team 4 default (their 3rd submission): hp 400, floor -20, cut 625, depth 29, no EQ. Team 4 tuned: hp 400, floor -25, cut 750,
depth 25, EQ [2, 0, 2, 0, 0, 0, 0, 2] dB.
Check: tests/test_shape.py reproduces their shape2.py (local copy outside the repo) to max |diff| < 1e-12 on 4 configs x 3
random 3 s signals.

## Rule (fixed before any result)
- Baseline = P2. Shaping is applied to the cached P2 16-bit outputs (outputs/r2post_p2, the gate files of docs/exp_r2_post.md).
  These are not bit-identical to main.py: at most 1 LSB from the 16-bit writer and from MP-SENet torch numerics; validation
  PESQ 3.8437 vs 3.8430 in the e2e (d) run. Regenerating with main.py costs ~28 s/file, about 20 h for the ~2,600 gate files,
  so we use the cache. Every delta is paired on the same P2 file, before vs after shaping.
- Selection on gen dev only: **G_unseen3_dev (328)**. It is the only dev set with cached P2 outputs. The other dev sets would
  need about 6 h of MP-SENet / ZipEnhancer runs, so they are not used. Configs are ranked by mean PESQ (eval.py --pred-dir).
  The order is fixed in scripts/gen/r2_shape.py screen:
  team 4 default and tuned; then coordinate passes (at most 2) from the better of the two over hp {300, 400, 500},
  floor {-15, -20, -25, -30}, cut {625, 750, 1000, 1500}, depth {10, 15, 20, 25, 30}, EQ off/on (team 4's vector);
  ablations of the best (shelf only, high-pass only); family "prepost" = P2's fusion output before the learned post-filter
  gain (gain := 1), unshaped and with the 3 best P2 configs. At most 60 configs. Selected = the maximum mean.
  Validation and val_remix are not used for selection.
- Gate (selected config only; each gen_test set is scored once):
  - primary: pooled paired delta vs P2 on G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test + G_low (1476 files)
    > 0 with z >= 2.5;
  - not concentrated: with the noise category of the largest summed gain left out, pooled delta > 0 with z >= 2; per-category and
    per-SNR deltas are reported;
  - secondary: validation delta >= -0.03, val_remix delta >= -0.02;
  - level probe (validation input -30/-20/-10/0 dB, cached P2 probe outputs + shaping): range <= 0.02.
  - SNR change is reported; it is not gated.
- Sanity (not gated): PESQ(clean, shape(clean)) on validation for team 4 default, team 4 tuned and the selected config.
- If it passes: optional final stage in main.py (exp/r2-shape only), CPU overhead per file, full e2e. No export.

## Results (2026-12-10; logs/r2_shape/{tail,screen,sanity,diag,report}.log, gate_r2shape_hp0_f-15_c625_d10.txt)
**Verdict: NO-GO for P3.** Every shaping config is worse than P2 on G_unseen3_dev; the best costs −0.244 (z −24.4). The
selected config fails the gate on every PESQ criterion (pooled −0.273, z −57.6). Nothing goes into main.py. Step 7 (main.py stage,
CPU overhead, e2e) was not run. The filter itself costs about 11 ms per file.
Eval rows: results/experiments.csv at 00abc5e (screen) and 7fc5121 (sanity, diag, gate), all clean hashes.

### D2: istft zero tail (logs/r2_shape/tail.txt, scripts/gen/r2_shape_tail.py)
No zero tail in any P2 stage, so there is nothing to fix. MP-SENet and ZipEnhancer call torch.istft without length=, but their
hop is 100 and 48000 % 100 = 0, so the centred istft returns all 48000 samples. z11a (gru_mask) and the post-filter pass
length=. Mean |x| of the last 256 samples / previous 256 (ratio of means; files whose last 128 samples are all zero):

| output | validation (164) | G_unseen3_dev (328) | fresh float, 4 validation files |
|---|---|---|---|
| clean (reference) | 0.975 (0) | 0.975 (0) | |
| z11a | 0.896 (0) | 0.889 (0) | 0.879 (0) |
| MP-SENet DNS | 0.958 (0) | 0.941 (0) | 0.917 (0) |
| ZipEnhancer | 0.959 (0) | 0.950 (0) | 0.937 (0) |
| P2 | 0.921 (0) | 0.872 (0) | 0.899 (0) |

(Not tested here: a non-multiple-of-100 length would zero at most 99 end samples in MP-SENet, and the hidden files are all
48000 samples.)

### Sanity: PESQ(clean, shape(clean)), validation (scripts/gen/r2_shape.py sanity)
| config | PESQ (min) | course SNR |
|---|---|---|
| team 4 default (hp400 f-20 c625 d29) | 4.3593 (4.026) | +2.38 dB |
| team 4 tuned (hp400 f-25 c750 d25 + EQ) | 4.4197 (4.090) | +2.36 dB |
| selected (no hp, c625 d10) | 4.5331 (3.592) | +14.02 dB |

On clean speech, PESQ largely compensates the filter: only about 0.2-0.3 below the maximum, even with a -29 dB shelf.

### Screen on G_unseen3_dev (selection; P2 = 3.0054, SNR +0.10 dB; 34 configs, all with eval.py --pred-dir)
| # | config (source) | PESQ | delta vs P2 (z) | SNR |
|---|---|---|---|---|
| 1 | **hp0 f-15 c625 d10 (P2) = selected** (ablation: shelf only) | 2.7616 | −0.244 (−24.4) | |
| 2 | prepost, unshaped (P2 fusion, post-filter gain := 1) | 2.6792 | −0.326 (−25.5) | +0.16 |
| 3 | prepost + hp300 f-15 c625 d10 EQ | 2.6257 | −0.380 (−28.3) | +0.10 |
| 4 | prepost + hp300 f-15 c625 d10 | 2.5875 | −0.418 (−30.2) | +0.10 |
| 5 | hp300 f-15 c625 d10 EQ (P2; coordinate-search optimum) | 2.5762 | −0.429 (−27.1) | +0.08 |
| | hp300 f-15 c625 d10 (P2) | 2.5493 | −0.456 (−28.0) | +0.08 |
| | prepost + hp0 f-15 c625 d10 | 2.5660 | −0.439 (−30.5) | +0.19 |
| | hp300 f-15 c0 EQ (ablation: high-pass + EQ only) | 2.4002 | −0.605 (−28.8) | +0.02 |
| | team 4 default hp400 f-20 c625 d29 | 1.9993 | −1.006 (−35.9) | +0.06 |
| | team 4 tuned hp400 f-25 c750 d25 EQ | 1.7259 | −1.280 (−38.4) | +0.00 |

All 34 rows are in logs/r2_shape/screen.csv. The pattern is monotone: the milder the filter, the smaller the loss (depth
10 > 15 > 20 > 25 > 30; floor −15 > −20 > −25 > −30). The high-pass is the most harmful part (alone −0.605; the 10 dB shelf
alone −0.244). Shaping also does not help the fusion output before the post-filter; the learned gain is worth +0.326 over that.

### Diagnostic: the same filter on plain enhancer outputs (G_unseen3_dev, not selection)
| input | unshaped | team 4 default | team 4 tuned | selected |
|---|---|---|---|---|
| MP-SENet DNS (cached) | 2.1835 | 2.7545 (+0.571, z +42.6) | 2.8034 (+0.620, z +43.6) | 2.2702 (+0.087) |
| ZipEnhancer (cached) | 2.1556 | 2.6858 (+0.530, z +39.8) | 2.7377 (+0.582, z +41.3) | 2.2356 (+0.080) |
| P2 | 3.0054 | 1.9993 (−1.006) | 1.7259 (−1.280) | 2.7616 (−0.244) |

On a normal (DNS-type) enhancer output, team 4's filter reproduces gains of their size, about +0.5-0.6. On P2 it costs about 1.0.
P2's post-filter was trained on −PESQ: it already moves the spectral balance to a PESQ optimum (+0.15 validation to +0.38 G_multi_test over z11a), which
was the hypothesis's caveat. A fixed filter on top then pushes away from that optimum. The shaped pretrained models
(≤ 2.80) also stay below P2 (3.01).
The 16-bit write adds to the loss. P2's output is quiet (~−43 dBFS RMS), so after a −29 dB shelf the high band is near 1 LSB.
On 9 files, PESQ from the 16-bit file differs from in-memory float shaping by up to ±0.3. The float result is still about −1.

### Gate: selected config hp0 f-15 c625 d10 vs P2 (gen_test scored once)
| set | n | P2 PESQ / SNR | shaped PESQ / SNR | delta ± SE | z |
|---|---|---|---|---|---|
| validation | 164 | 3.8437 / −0.02 | 3.5367 / +0.02 | −0.3070 ± 0.0125 | −24.5 |
| val_remix | 328 | 3.7154 / +0.00 | 3.4241 / +0.04 | −0.2913 ± 0.0097 | −30.0 |
| G_unseen3_dev (selection) | 328 | 3.0054 / +0.10 | 2.7616 / — | −0.2438 ± 0.0100 | −24.4 |
| G_unseen_test | 328 | 3.6026 / −0.01 | 3.3045 / +0.03 | −0.2981 ± 0.0091 | −32.6 |
| G_unseen2_test | 328 | 3.2691 / +0.10 | 2.9945 / +0.13 | −0.2746 ± 0.0094 | −29.2 |
| G_unseen3_test | 328 | 3.1436 / +0.10 | 2.8856 / +0.13 | −0.2580 ± 0.0102 | −25.3 |
| G_multi_test | 164 | 3.2950 / +0.10 | 3.0195 / +0.14 | −0.2755 ± 0.0150 | −18.4 |
| G_low | 328 | 2.5946 / +0.06 | 2.3350 / +0.06 | −0.2596 ± 0.0110 | −23.7 |
| **pooled 5 test sets** | 1476 | | SNR change +0.03 dB | **−0.2729 ± 0.0047** | **−57.6** |

- Per SNR (pooled): −10 dB −0.238, −5 dB −0.265, 0 dB −0.277, +5 dB −0.279, +10 dB −0.297. The loss is uniform and slightly
  larger at high SNR.
- Per noise category: 236 of 247 categories are negative. The 11 positive ones are 1-3 file mixtures. Leaving out the category
  with the largest summed gain gives −0.2734 (z −58.0). The loss is not concentrated anywhere.
- Level probe −30/−20/−10/0 dB: 3.5367 at every level (range 0.0000). The filter is linear, and P2 is level-invariant.
- SNR: unchanged (+0.03 dB pooled, +0.04 validation). This is not a PESQ/SNR trade-off.
- Gate: FAIL (pooled, leave-top-category-out, validation, val_remix); PASS (probe). **RESULT: FAIL.**

### Notes for the report / team
- Team 4's gain does not transfer to a system whose last stage is already PESQ-trained. In our measurements the filter
  helps a normal enhancer (+0.5-0.6 on MP-SENet / ZipEnhancer outputs) and hurts P2 (−0.24 to −1.28).
- If anything of this idea were tried again, it would have to go inside the post-filter's training, as a fixed pre-emphasis
  the PESQ loss can adapt to, not after it. That would need retraining, so it is out of scope here.
