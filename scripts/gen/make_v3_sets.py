"""Synthetic-noise evaluation sets v3_dev / v3_test (exp/r2-ext, CJY review; information only, never for gating).

Attribution: the 16 noise kinds and their formulas are ported from experiments/scripts/make_ood_eval_v3.py by
CHOI JUNYEONG (team 13), branch CJY-noise-reduction of the submission repo, commit e1ce987 (2026-12-02), used with
the author's team permission; see docs/cjy_review.md. Changes from the original: our manifest format (data/gen/<set>/
{clean,noisy}/ + samples.csv, as scripts/gen/make_gen_sets.py), balanced round-robin kinds, babble / speech_shaped
draw only utterances of *other speakers*, our seeds, our joint peak guard (0.99) and SNR verification.

Sets (clean = the 164 challenge validation clean files, as every gen_* set):
  v3_dev  164  each clean file once,  seed 3031
  v3_test 328  each clean file twice, seed 3030
Kind k = j mod 16 (j = running index), SNR = SNRS[(j // 16 + k) mod 7] in {-10, -5, 0, 5, 10, 15, 20} dB,
noise reverberated (exponential-decay noise RIR, 0.3-0.8 s) for odd j // 16. Mixing over the whole file
(mix = clean + n sqrt(Pc / (Pn 10^(snr/10)))), joint peak guard if |mix| > 0.99, 16-bit PCM.
Note: a model trained with synthetic noise (gru_v8p2z11a) is not cleanly tested by v3.
Run: python -I scripts/gen/make_v3_sets.py [--sets v3_dev v3_test]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "src")]
from nrc.io import EXTRA_SPLITS, load_manifest, read_row, resolve_data_root, to_pcm16  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SR, N = 16000, 48000
SNRS = [-10, -5, 0, 5, 10, 15, 20]
T = np.arange(N) / SR
F = np.fft.rfftfreq(N, 1 / SR)
KINDS = ["white", "pink", "brown", "violet", "hum", "beeps", "siren", "low_band", "high_band", "am_pink",
         "clicks", "rain", "speech_shaped", "babble", "music_like", "engine"]
SETS = {"v3_dev": (1, 3031), "v3_test": (2, 3030)}   # name -> (copies per clean file, seed)
PEAK = 0.99


# ---------------------------------------------------------------- noise kinds (ported, unchanged formulas)
def _shaped(rng, power):
    """White noise with an f^power slope (flat below 50 Hz so inaudible infrasound does not dominate)."""
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) * np.maximum(F, 50) ** power, N)


def _band(rng, lo, hi):
    spec = np.fft.rfft(rng.standard_normal(N))
    spec[(F < lo) | (F > hi)] = 0
    return np.fft.irfft(spec, N)


def _clicks(rng, per_sec, tau_ms):
    z = np.zeros(N)
    k = max(1, int(per_sec * N / SR))
    z[rng.integers(0, N, k)] = rng.standard_normal(k)
    tau = tau_ms * 1e-3 * SR
    return fftconvolve(z, np.exp(-np.arange(int(5 * tau)) / tau))[:N]


def _harmonics(f0, amp_decay=1.0, n_harm=8):
    return sum(np.sin(2 * np.pi * f0 * h * T) / h ** amp_decay for h in range(1, n_harm + 1) if f0 * h < 7800)


def make_noise(kind, rng, speech):
    """speech: [M, N] clean utterances of other speakers (babble, speech_shaped)."""
    if kind == "white":
        return rng.standard_normal(N)
    if kind in ("pink", "brown", "violet"):
        return _shaped(rng, {"pink": -0.5, "brown": -1.0, "violet": 1.0}[kind])
    if kind == "hum":
        f0 = float(rng.choice([50, 60, 100, 120]))
        return 0.02 * rng.standard_normal(N) + _harmonics(f0)
    if kind == "beeps":
        gate = (np.sin(2 * np.pi * rng.uniform(1, 4) * T) > 0).astype(float)
        return np.sin(2 * np.pi * rng.uniform(800, 3500) * T) * gate + 0.01 * rng.standard_normal(N)
    if kind == "siren":
        f = 900 + 500 * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * T)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.01 * rng.standard_normal(N)
    if kind == "low_band":
        return _band(rng, 100, 1000)
    if kind == "high_band":
        return _band(rng, 3000, 7500)
    if kind == "am_pink":
        return _shaped(rng, -0.5) * (1 + 0.9 * np.sin(2 * np.pi * rng.uniform(2, 8) * T + rng.uniform(0, 6.28)))
    if kind == "clicks":
        return _clicks(rng, rng.uniform(8, 40), rng.uniform(0.3, 3)) + 0.01 * rng.standard_normal(N)
    if kind == "rain":
        return _clicks(rng, rng.uniform(400, 1500), 0.2) + 0.05 * _band(rng, 2000, 7500)
    if kind == "speech_shaped":
        avg = np.sqrt(np.mean(np.abs(np.fft.rfft(speech, axis=1)) ** 2, axis=0))
        return np.fft.irfft(np.fft.rfft(rng.standard_normal(N)) * avg, N)
    if kind == "babble":
        return sum(speech[j] / max(np.sqrt(np.mean(speech[j] ** 2)), 1e-6)
                   for j in rng.choice(len(speech), 6, replace=False))
    if kind == "music_like":
        z = np.zeros(N)
        for _ in range(int(rng.integers(3, 6))):
            f0 = 110 * 2 ** (int(rng.integers(0, 36)) / 12)
            z += np.exp(-(T % rng.uniform(0.4, 1.0)) * rng.uniform(2, 6)) * _harmonics(f0, n_harm=5)
        return z
    if kind == "engine":
        f0 = rng.uniform(30, 120) * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.2, 1) * T))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        return sum(np.sin(h * ph) / h for h in range(1, 12)) + 0.015 * _shaped(rng, -1.0)
    raise ValueError(kind)


def reverb(rng, z):
    length = int(rng.uniform(0.3, 0.8) * SR)
    return fftconvolve(z, rng.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length))[:N]


# ---------------------------------------------------------------- shared writer (also used by make_stress_set.py)
def speaker(segment_id: str) -> str:
    return segment_id.split("_")[0]


def mix(c: np.ndarray, n: np.ndarray, snr: float) -> tuple[np.ndarray, np.ndarray, bool]:
    pc, pn = float(np.mean(c ** 2)), float(np.mean(n ** 2))
    assert pc > 0 and pn > 0
    y = c + n * np.sqrt(pc / (pn * 10 ** (snr / 10)))
    pk = float(np.max(np.abs(y)))
    if pk > PEAK:
        return c * (PEAK / pk), y * (PEAK / pk), True
    return c, y, False


def load_validation():
    root = resolve_data_root(None)
    df = load_manifest(root, "validation").sort_values("segment_id").reset_index(drop=True)
    clean = [read_row(root, r, "clean").astype(np.float64) for _, r in df.iterrows()]
    assert all(c.size == N for c in clean), "validation clean files must be 48000 samples"
    return df, clean


def write_set(name: str, items: list[dict], verify_snr: bool = True) -> str:
    """items: {sid, clean, noisy, noise_category, noise_collection, noise_code, noise_difficulty, target_snr_db,
    clean_id, ...extra}. Writes data/gen/<name>/ and samples.csv, validates the manifest, checks length / SNR."""
    out = EXTRA_SPLITS[name]
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.wav"):
            old.unlink()
    rows = []
    for it in items:
        sid = it["sid"]
        crel, nrel = f"clean/{sid}.wav", f"noisy/{sid}_noisy.wav"
        for rel, x in ((crel, it["clean"]), (nrel, it["noisy"])):
            pcm, clipped = to_pcm16(x)
            assert clipped == 0, f"{name}/{rel}: {clipped} clipped samples"
            sf.write(str(out / rel), pcm, SR, subtype="PCM_16")
        rows.append({"segment_id": sid, "clean_path": crel, "noisy_path": nrel, "sample_rate_hz": SR,
                     "num_samples": int(it["clean"].size), "split": name,
                     **{k: v for k, v in it.items() if k not in ("sid", "clean", "noisy")}})
    man = pd.DataFrame(rows).sort_values("segment_id").reset_index(drop=True)
    man.to_csv(out / "samples.csv", index=False, encoding="utf-8")
    load_manifest(resolve_data_root(None), name)  # validate
    errs = []
    for _, m in man.iterrows():
        cc, _ = sf.read(str(out / m.clean_path), dtype="float64")
        yy, sr = sf.read(str(out / m.noisy_path), dtype="float64")
        assert sr == SR and cc.ndim == yy.ndim == 1 and cc.size == yy.size == m.num_samples == N
        if verify_snr:
            errs.append(abs(10 * np.log10(np.sum(cc ** 2) / np.sum((yy - cc) ** 2)) - m.target_snr_db))
    msg = (f"{name}: {len(man)} files; SNR {man.target_snr_db.value_counts().sort_index().to_dict()}; "
           f"category {man.noise_category.value_counts().sort_index().to_dict()}")
    if errs:
        assert max(errs) < 0.05, f"{name}: SNR error {max(errs):.4f} dB"
        msg += f"; max |SNR err| {max(errs):.4f} dB"
    return msg


def build(name: str, df: pd.DataFrame, clean: list) -> str:
    copies, seed = SETS[name]
    rng = np.random.default_rng(seed)
    spk = np.array([speaker(s) for s in df.segment_id])
    allc = np.stack(clean)
    items, n_guard = [], 0
    for j in range(copies * len(df)):
        i = j % len(df)
        k = j % len(KINDS)
        rnd = j // len(KINDS)
        kind = KINDS[k]
        snr = float(SNRS[(rnd + k) % len(SNRS)])
        others = allc[spk != spk[i]]
        z = make_noise(kind, rng, others)
        wet = rnd % 2 == 1
        if wet:
            z = reverb(rng, z)
        c, y, g = mix(clean[i], z, snr)
        n_guard += g
        items.append({"sid": f"{df.segment_id[i]}_v3{j // len(df)}", "clean": c, "noisy": y,
                      "noise_category": kind, "noise_collection": "synthetic",
                      "noise_code": "reverb" if wet else "dry", "noise_difficulty": "v3",
                      "target_snr_db": snr, "clean_id": df.segment_id[i]})
    return write_set(name, items) + f"; peak-guarded {n_guard}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    args = ap.parse_args(argv)
    df, clean = load_validation()
    log = [build(s, df, clean) for s in args.sets]
    with open(REPO / "logs" / "gen_sets.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
