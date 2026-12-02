# Report figures: gru_v8p2z10a + rms_norm (current candidate; time-shift TTA failed its gate, so none)

`python scripts/gen/r2_final_figures.py --config configs/dl/gru_v8p2z10a.yaml` (log: logs/r2_final_figures.log).
Each figure shows noisy / enhanced / clean, with each panel RMS-normalised and an 80 dB colour range. The file is the
median-PESQ file of its category; the rule was fixed before any figure was viewed (see the script docstring). PESQ
values are from scripts/eval.py.

| figure | file | PESQ noisy → enhanced | note (removed / kept / artefacts) |
|---|---|---|---|
| babble.png | gen_unseen2_test speaker015_utt01_seg0011_gu21, WHAM! loc25, 0 dB | 1.07 → 2.64 | Removed the dense babble floor and most competing-talker energy above 1 kHz. Kept the target's voiced segments below about 2 kHz. Lost most of the target's harmonics and fricatives above 3 kHz, and short fragments of other talkers remain. |
| broadband.png | validation speaker040_utt01_seg0018, NOISEX-92 broadband, 5 dB | 1.11 → 3.23 | Removed almost all of the flat broadband floor. Kept the voiced onsets below 1 kHz and some 2–4 kHz bursts. Over-suppressed the upper formants and harmonics, which the clean signal has up to 8 kHz. |
| tonal.png | gen_unseen2_test speaker015_utt01_seg0007_gu20, UrbanSound8K siren, 0 dB | 1.09 → 2.93 | Removed the siren band (about 1–1.5 kHz) and its harmonics. Kept speech harmonics below 1 kHz and part of the 2–4 kHz range. Attenuated the 1–3 kHz harmonics of the long vowel at 0.3–1.0 s along with the siren. |
| impulsive.png | gen_unseen_test speaker016_utt01_seg0018_gu0, ESC-50 can_opening, 5 dB | 1.23 → 3.02 | Weakened the transient streaks. Kept speech structure across the whole band. Left a gap in the high-frequency harmonics at about 1.1–1.8 s. |
| low_snr.png | gen_low speaker016_utt02_seg0005_gl1, own validation noise (wind) at −10 dB | 1.05 → 1.80 | Removed the low-frequency wind rumble below 0.5 kHz. Kept speech harmonics at 1–6 kHz in both active parts. Lost the speech energy below 0.5 kHz together with the wind. |

**Artefact common to every figure:** the enhanced panel shows a steady narrow line near 0.6–0.7 kHz, which is also
visible in speech pauses.

It was measured on the broadband file in the pause at 1.35–1.45 s. The pause residual is −57 dBFS and the file is at
−36 dBFS. 59 % of the pause power lies in the 660 Hz peak. The clean signal's background in the same pause is −44.7 dBFS,
so the residual is quieter than the clean background.

| model | share of pause power in the peak | peak frequency |
|---|---|---|
| z10a | 0.59 | 660 Hz |
| z9b | 0.61 | 660 Hz |
| z9a | 0.41 | 610 Hz |
| z8w | 0.42 | 610 Hz |
| zw80 | 0.53 | 610 Hz |
| z3e | 0.39 | 470 Hz |

The residual is therefore long-standing; z10a did not introduce it. It is only measured here, not fixed.
