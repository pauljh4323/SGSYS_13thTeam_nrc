# Submission robustness check (2026-12-06, branch fix/r2-robust)

Why: z11a (sub-20261203) was submitted 2026-12-03 and is still unscored, and the TA sheet says a new hidden
test set may be introduced. Goal: run the submission repo exactly as the TA would, then probe main.py with
inputs a new hidden set might bring. CPU only; exp/r2-z13 and Colab untouched; the submission repo was not changed.

## 1. Fresh clone of the submission repo (as the TA)

- `git clone https://github.com/pauljh4323/sig_NalS_ANd_sYS_tem-team13-NoiseRC` (main) into a temp folder
  outside the experiment repo. HEAD = `8c5841c4e64852210717327ddd9608b23f57045f` = tag `sub-20261203`,
  which **matches docs/submissions.md** (sub-20261203 row).
- README steps only, in cmd: `python -m venv .venv` (base Python 3.12.16), `.venv\Scripts\activate`,
  `pip install -r requirements.txt` -> torch 2.15.0+cpu, numpy 2.5.4, scipy 1.18.1, soundfile 0.14.0,
  PyYAML 6.0.3. Install OK.
- 164 validation noisy WAVs copied into `input/`, then `python main.py`: processed=164 failed=0
  clipped_samples=0, 27.8 s on CPU.
- Output: 164 files, names identical to input, fs / channels / frames / subtype identical 164/164,
  all finite, max peak 0.499 (no clipping).
- **Validation PESQ-WB 3.6893 / SNR −0.15 dB = the recorded z11a score** (nrc.metrics, pesq 0.0.4; clean
  used for evaluation only). Log: `logs/fresh_clone_sub20261203.log`.

README notes (none blocks a run):

| # | README point | Status |
|---|---|---|
| R1 | `.venv\Scripts\activate` is cmd syntax inside a `bash` block | works in cmd; PowerShell needs `.venv\Scripts\Activate.ps1` (may hit the execution policy), Git Bash `source .venv/Scripts/activate`. Ambiguous only |
| R2 | 실행 paragraph says outputs are "16 kHz 모노" | inaccurate: main.py keeps the input's sample rate and channel count (enhanced mono mix on every channel). True for the challenge data (16 kHz mono) |
| R3 | "Python 3.12" with no patch level | fine (3.12.16 used) |
| R4 | `pip install` needs network for the torch CPU index (`--extra-index-url` in requirements.txt) | install time only; inference is offline |

## 2. Robustness set (`scripts/robust_check.py`)

Generated from one validation noisy file (tiled/resampled) in a temp `input/`, run through `main.py` in a
subprocess, checked for name, fs, channels, frame count, subtype, finite samples and extra files.

| Case | sub-20261203 (submitted) | fix/r2-robust |
|---|---|---|
| 0.5 s / 2.9 s / 3 s / 3.1 s / 10 s, 16 kHz mono PCM_16 | PASS | PASS (byte-identical) |
| silence (all zeros) | PASS (zeros out) | PASS (byte-identical) |
| DC offset +0.3 | PASS | PASS (byte-identical) |
| near full scale (−0.01 dBFS peak) | PASS | PASS (byte-identical) |
| hard-clipped input (x4) | PASS | PASS (byte-identical) |
| −45 dBFS RMS | PASS (rms_norm lifts it) | PASS (byte-identical) |
| int24 (PCM_24) | **FAIL: written as PCM_16** | PASS (PCM_24) |
| float32 (FLOAT) | **FAIL: written as PCM_16** | PASS (FLOAT) |
| uint8 (PCM_U8) | **FAIL: written as PCM_16** | PASS (PCM_U8) |
| stereo | PASS (mono mix on both channels) | PASS (byte-identical) |
| 8 kHz / 48 kHz | PASS (resampled to 16 kHz and back) | PASS (byte-identical) |
| uppercase `.WAV` | PASS | PASS (byte-identical) |
| file in subfolder `input/sub/` | PASS (mirrored to `output/sub/`, documented) | PASS (byte-identical) |
| empty WAV (0 samples) | PASS (copied through, documented fallback) | PASS |
| corrupt `.wav` (not RIFF/WAVE) | PASS (byte copy, run continues) | PASS |
| non-WAV file `notes.txt` | PASS (not in output) | PASS |
| nothing extra in output/ | PASS | PASS |

No case crashed the run (per-file try/except with copy-through).

Subfolders are kept as is (team decision 2026-12-06): `input/sub/x.wav` -> `output/sub/x.wav` (same relative
path). The TA input has always been flat (all files directly in `input/`), so this case does not arise in
practice; flattening into `output/` could make two inputs with the same name in different folders collide
(one output silently overwriting the other), which would break the one-output-per-input rule. Logs:
`logs/robust_check_sub20261203.log`, `logs/robust_check_fix_r2_robust.log`.

The only failure is the output subtype: main.py always wrote 16-bit PCM. Sample rate, channels, length and
name were already kept, so the failure only matters if a new hidden set uses 24-bit, float or 8-bit WAVs.
All challenge data so far is 16-bit PCM.

## 3. Fix (branch fix/r2-robust from r2-prep 1c6c24a; not pushed to the submission repo)

- `main.py`: inputs whose subtype is not PCM_16 are written by `_write_same_format` with the input's subtype
  and container (WAV / WAVEX / RF64), clipped to [−1, 1] (no integer wrap-around). The PCM_16 fallback is
  used only if libsndfile cannot write that subtype. **PCM_16 inputs take the original write path
  unchanged**, so normal 16 kHz mono 3 s files cannot change.
- `tests/test_main_robust.py` (plain script, no data or weights): subtype × (16 kHz mono / stereo / 8 kHz
  odd length / 48 kHz / 0.5 s) preserved for PCM_16, PCM_24, PCM_32, PCM_U8, FLOAT, DOUBLE; PCM_16 mono output
  byte-identical to the pre-fix `write_wav_pcm16` path; over-range output clipped, not wrapped; a batch with
  `.WAV`, a subfolder, an empty and a corrupt WAV and a `.txt` file gives exactly the expected files. 4/4 ok;
  fails on the pre-fix main.py (`PCM_24` case).
- Bit-identity: fix/r2-robust main.py on the 164 validation files (torch 2.15.0+cpu venv from the fresh
  clone): **164/164 outputs byte-identical** to the submitted sub-20261203 outputs. Robustness set: every
  output byte-identical except int24 / float32 / uint8 (now in their own subtype).

Merged into r2-prep with `--no-ff` (2026-12-06), together with the README fix (activate commands for cmd /
PowerShell / Git Bash; outputs keep the input's sample rate, channels, length and WAV subtype) in README.md and
scripts/submission_README.tmpl.md. r2-ready is not moved and the submission repo is not re-exported; that
happens with the next submission. r2-prep was then merged into exp/r2-z13 so the z13 eval uses this main.py.

The team decides whether to re-export and resubmit (scripts/export_submission.py from a tag on r2-prep after
merging fix/r2-robust). The fix changes no validation/hidden-format output, so it does not affect the score
of 16-bit inputs.
