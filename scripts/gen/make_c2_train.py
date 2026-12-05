"""exp/r2-c2: build the selector training set c2_train (data/gen/c2_train, git-ignored).

Rule: docs/exp_r2_c2.md (CLAUDE.md "Round-2 C2 rule"). Fit data only: challenge train clean speech + external train_pool noise.
  N = 4000 mixtures, seed 2031. Clean: a random challenge train file (1296 files, 36 speakers), whole file (3 s).
  Noise: corpus uniform over the 8 corpora (splits/gen/<corpus>_train_pool.txt), a random file, made active with
  noiselib.active_noise (redrawn if nearly silent), a random looped excerpt of the clean length.
  75 % one noise, 25 % two noises from two different corpora, each normalised to unit power and summed.
  SNR uniform in [-5, 15] dB (whole-file power, as make_gen_sets.mix); then the mix and the clean are scaled together by a
  gain uniform in [-30, 0] dB (level variation as in the probe); joint peak guard 0.99; 16-bit PCM.
Manifest columns as make_gen_sets.py + noise_file2, level_gain_db, speaker. noise_code = primary noise file stem
(the CV group: split by recording).
Run: python -I scripts/gen/make_c2_train.py [--n 4000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "src")]
from noiselib import ALL_CORPORA, REPO, active_noise, list_corpus, loop_excerpt, read_noise  # noqa: E402
from nrc.io import EXTRA_SPLITS, load_manifest, read_row, resolve_data_root, split_root, to_pcm16  # noqa: E402

NAME, SEED, PEAK = "c2_train", 2031, 0.99
P_TWO, SNR_LO, SNR_HI, G_LO, G_HI = 0.25, -5.0, 15.0, -30.0, 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    root = resolve_data_root(None)
    tr = load_manifest(root, "train")
    troot = split_root(root, "train")
    pools = {c: (REPO / "splits" / "gen" / f"{c}_train_pool.txt").read_text(encoding="utf-8").split() for c in ALL_CORPORA}
    cls = {c: {r["rel"]: r["cls"] for r in list_corpus(c)} for c in ALL_CORPORA}
    demand_cache: dict[str, np.ndarray] = {}  # only the 12 long DEMAND files are cached (memory)
    silent: set[str] = set()

    def noise(c: str, n: int):
        while True:
            rel = pools[c][int(rng.integers(len(pools[c])))]
            if rel in silent:
                continue
            x = demand_cache.get(rel)
            if x is None:
                x, _ = active_noise(read_noise(rel))
            if x is None:
                silent.add(rel)
                continue
            if c == "demand":
                demand_cache[rel] = x
            off = int(rng.integers(0, x.size - n + 1)) if x.size >= n else int(rng.integers(0, x.size))
            return rel, cls[c][rel], off, loop_excerpt(x, n, off)

    out = EXTRA_SPLITS[NAME]
    for sub in ("clean", "noisy"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in (out / sub).glob("*.wav"):
            old.unlink()
    rows, n_guard = [], 0
    for i in range(a.n):
        r = tr.iloc[int(rng.integers(len(tr)))]
        c = read_row(troot, r, "clean")
        two = rng.random() < P_TWO
        corp = rng.choice(len(ALL_CORPORA), size=2 if two else 1, replace=False)
        parts = [noise(ALL_CORPORA[int(k)], c.size) for k in corp]
        if two:
            nz = sum(p[3] / np.sqrt(np.mean(p[3] ** 2)) for p in parts)
        else:
            nz = parts[0][3]
        snr = float(rng.uniform(SNR_LO, SNR_HI))
        gdb = float(rng.uniform(G_LO, G_HI))
        pc, pn = float(np.mean(c ** 2)), float(np.mean(nz ** 2))
        g = 10 ** (gdb / 20)
        y = (c + nz * np.sqrt(pc / (pn * 10 ** (snr / 10)))) * g
        cc = c * g
        pk = float(np.max(np.abs(y)))
        if pk > PEAK:
            cc, y = cc * (PEAK / pk), y * (PEAK / pk)
            n_guard += 1
        sid = f"c2_{i:05d}"
        crel, nrel = f"clean/{sid}.wav", f"noisy/{sid}_noisy.wav"
        for rel, x in ((crel, cc), (nrel, y)):
            pcm, clipped = to_pcm16(x)
            assert clipped == 0, (sid, clipped)
            sf.write(str(out / rel), pcm, 16000, subtype="PCM_16")
        coll = "+".join(ALL_CORPORA[int(k)] for k in corp)
        rows.append({"segment_id": sid, "clean_path": crel, "noisy_path": nrel, "sample_rate_hz": 16000,
                     "num_samples": int(c.size), "noise_category": "+".join(p[1] for p in parts),
                     "noise_collection": coll, "noise_code": Path(parts[0][0]).stem, "noise_difficulty": "c2",
                     "target_snr_db": round(snr, 3), "split": NAME, "clean_id": r.segment_id,
                     "speaker": r.segment_id.split("_")[0], "noise_file": parts[0][0], "noise_offset": parts[0][2],
                     "noise_file2": parts[1][0] if two else "", "noise_offset2": parts[1][2] if two else -1,
                     "level_gain_db": round(gdb, 3)})
        if (i + 1) % 500 == 0:
            print(f"{i + 1} / {a.n}", flush=True)
    man = pd.DataFrame(rows)
    man.to_csv(out / "samples.csv", index=False, encoding="utf-8")
    load_manifest(root, NAME)  # validate
    print(f"{NAME}: {len(man)} files, peak-guarded {n_guard}; two-noise {int((man.noise_file2 != '').sum())}; "
          f"primary corpus {man.noise_collection.str.split('+').str[0].value_counts().to_dict()}; "
          f"speakers {man.speaker.nunique()}, clean files {man.clean_id.nunique()}, noise recordings {man.noise_code.nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
