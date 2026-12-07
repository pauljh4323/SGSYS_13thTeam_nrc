"""exp/r2-ext CJY review: CPU wall time of a gru_mask config over 483 files (= hidden-test size), main.py-like loop
(read 16-bit WAV, enhance, write 16-bit WAV to a temp dir). Files: gen_unseen_test (328) + the first 155 of
gen_multi_test, sorted by segment_id. Run: python scripts/gen/r2_tta_cpu.py configs/dl/<cfg>.yaml [...] >> logs/r2_tta_cpu.log
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from nrc.io import EXTRA_SPLITS, to_pcm16  # noqa: E402
from nrc.methods import get_method  # noqa: E402


def files() -> list[Path]:
    import pandas as pd
    out = []
    for s, n in (("gen_unseen_test", 328), ("gen_multi_test", 155)):
        man = pd.read_csv(EXTRA_SPLITS[s] / "samples.csv").sort_values("segment_id").head(n)
        out += [EXTRA_SPLITS[s] / p for p in man.noisy_path]
    assert len(out) == 483
    return out


def main() -> int:
    paths = files()
    for cfg_path in sys.argv[1:]:
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        fn = get_method(cfg["method"], **cfg.get("params", {}))
        fn(sf.read(str(paths[0]), dtype="float32")[0], 16000)  # model load outside the timing
        with tempfile.TemporaryDirectory() as td:
            t0 = time.perf_counter()
            for p in paths:
                x, sr = sf.read(str(p), dtype="float32")
                y = fn(x, sr)
                assert y.size == x.size
                sf.write(os.path.join(td, p.name), to_pcm16(np.asarray(y))[0], sr, subtype="PCM_16")
            dt = time.perf_counter() - t0
        print(f"{time.strftime('%Y-%m-%d %H:%M')} {Path(cfg_path).stem}: 483 files {dt:.1f} s "
              f"({dt / 483:.3f} s/file, {dt / 60:.2f} min){'  FLAG > 15 min' if dt > 900 else ''} "
              f"| torch threads {__import__('torch').get_num_threads()} | cpu_count {os.cpu_count()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
