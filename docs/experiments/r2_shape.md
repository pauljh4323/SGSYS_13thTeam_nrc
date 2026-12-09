# exp/r2-shape: fixed "PESQ shaping" post-filter on top of P2 (P3 = P2 + shaping)

Status: rule fixed 2026-12-10 before any shaping result. Candidate stays P2 (tag sub-20261209, r2-ready 5ba0ca1).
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

## Results
(pending)
