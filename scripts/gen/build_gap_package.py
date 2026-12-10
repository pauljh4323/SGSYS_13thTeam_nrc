"""exp/r2-gap: build data_ext/pkg/nrc_gap for Colab (upload the folder to MyDrive/nrc_gap).

Contents: <split>.npz (names, noisy int16; rows in samples.csv order) for each --splits entry; ref_cpu/<name> = the
local CPU fp16 outputs of the first 20 validation files (outputs/ext_gap/fpcheck_fp16, convert_gap_weights.py check)
for the Colab device check; MANIFEST.json (sha256 + size of every file). Noisy audio only: clean never leaves the PC.
The weights come with the git clone (weights/gap_predictor_fp16.pt).
Run (env nrc): python scripts/gen/build_gap_package.py --splits gen_unseen3_dev validation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from nrc.io import load_manifest, resolve_data_root, split_root  # noqa: E402

OUT = REPO / "data_ext" / "pkg" / "nrc_gap"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    data = resolve_data_root(None)
    for s in a.splits:
        root = split_root(data, s)
        names, X = [], []
        for r in load_manifest(data, s).itertuples():
            x, sr = sf.read(str(root / r.noisy_path), dtype="int16")
            assert sr == 16000 and x.ndim == 1 and len(x) == 48000, (r.noisy_path, sr, x.shape)
            names.append(Path(r.noisy_path).name)
            X.append(x)
        assert len(set(names)) == len(names), f"{s}: duplicate names"
        np.savez(OUT / f"{s}.npz", names=np.array(names), noisy=np.stack(X))
        print(f"{s}: {len(names)} files")
    ref = REPO / "outputs" / "ext_gap" / "fpcheck_fp16"
    refs = sorted(ref.glob("*.wav"))
    assert len(refs) == 20, f"{ref}: {len(refs)} wavs (run convert_gap_weights.py check first)"
    (OUT / "ref_cpu").mkdir()
    for p in refs:
        shutil.copy2(p, OUT / "ref_cpu" / p.name)
    files = {p.relative_to(OUT).as_posix(): [sha(p), p.stat().st_size] for p in sorted(OUT.rglob("*")) if p.is_file()}
    (OUT / "MANIFEST.json").write_text(json.dumps({"package": "nrc_gap", "files": files}, indent=1))
    print(f"{OUT}: {len(files)} files, {sum(v[1] for v in files.values()) / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
