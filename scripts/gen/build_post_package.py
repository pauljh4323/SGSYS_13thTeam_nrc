"""exp/r2-post: build data_ext/pkg/nrc_post for Colab (upload the folder to MyDrive/nrc_post).

Contents:
  dev/<split>.npz       for gen_unseen3_dev (selection) and validation (reference): int16 arrays noisy, clean, z11a,
                        mpdns, zip (rows in samples.csv order) + names; z11a = outputs/gru_v8p2z11a/<split>/noisy,
                        mpdns / zip = outputs/ext_mpsenet_dns|ext_zipenhancer/<split> (cached 16-bit outputs).
                        Used only for checkpoint selection, never for training.
  mpsenet/              MP-SENet (MIT, github.com/yxlu-0102/MP-SENet @ 89932cf): LICENSE, models/*.py, utils.py,
                        best_ckpt/config.json, best_ckpt/g_best_dns.
  zipenhancer/          ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base (Apache-2.0): configuration.json,
                        pytorch_model.bin, README.md.
  MANIFEST.json         SHA-256 and size of every file.
Run (env nrc): python scripts/gen/build_post_package.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "gen"))
from ext_infer import split_files  # noqa: E402

OUT = REPO / "data_ext" / "pkg" / "nrc_post"
SPLITS = ("gen_unseen3_dev", "validation")
SRC = {"z11a": "gru_v8p2z11a/{s}/noisy", "mpdns": "ext_mpsenet_dns/{s}", "zip": "ext_zipenhancer/{s}"}


def read16(p: Path) -> np.ndarray:
    x, sr = sf.read(str(p), dtype="int16")
    if sr != 16000 or x.ndim != 1:
        raise ValueError(f"{p}: sr {sr}, shape {x.shape}")
    return x


def fit(x: np.ndarray, n: int) -> np.ndarray:
    return np.pad(x, (0, max(0, n - len(x))))[:n]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "dev").mkdir(parents=True)
    for s in SPLITS:
        root, df = split_files(s)
        names, A = [], {k: [] for k in ("noisy", "clean", *SRC)}
        for r in df.itertuples():
            name = Path(r.noisy_path).name
            names.append(name)
            x = read16(root / r.noisy_path)
            A["noisy"].append(x)
            A["clean"].append(fit(read16(root / r.clean_path), len(x)))
            for k, pat in SRC.items():
                A[k].append(fit(read16(REPO / "outputs" / pat.format(s=s) / name), len(x)))
        np.savez(OUT / "dev" / f"{s}.npz", names=np.array(names), **{k: np.stack(v) for k, v in A.items()})
        print(f"{s}: {len(names)} files")
    mp = REPO / "data_ext" / "repos" / "MP-SENet"
    for rel in ("LICENSE", "utils.py", "models/model.py", "models/transformer.py", "models/conformer.py",
                "models/discriminator.py", "best_ckpt/config.json", "best_ckpt/g_best_dns"):
        (OUT / "mpsenet" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mp / rel, OUT / "mpsenet" / rel)
    zd = REPO / "data_ext" / "models" / "zipenhancer" / "iic" / "speech_zipenhancer_ans_multiloss_16k_base"
    (OUT / "zipenhancer").mkdir()
    for rel in ("configuration.json", "pytorch_model.bin", "README.md"):
        shutil.copy2(zd / rel, OUT / "zipenhancer" / rel)
    files = {p.relative_to(OUT).as_posix(): [sha(p), p.stat().st_size] for p in sorted(OUT.rglob("*")) if p.is_file()}
    (OUT / "MANIFEST.json").write_text(json.dumps({"package": "nrc_post", "files": files}, indent=1))
    print(f"{OUT}: {len(files)} files, {sum(v[1] for v in files.values()) / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
