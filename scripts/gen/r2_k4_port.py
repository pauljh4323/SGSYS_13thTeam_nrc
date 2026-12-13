"""exp/r2-k4loco port check: main.py K4 outputs on the first 20 validation files vs the teammate's per-file PESQ.

Teammate reference: CJY-ideas a55d483 docs/ideas/evidence/i13_k4_locoformer/val_164/val_perclip.csv (their kit on our
validation split, Colab CPU, torch 2.15.0+cpu), column pesq_ch96_peak09 (and pesq_p2 for P2 as a sanity row).
Rule (docs/experiments/r2_k4loco.md): every file within 0.01 PESQ.
Run (env nrc): python scripts/gen/r2_k4_port.py <out dir> [column=pesq_ch96_peak09]
"""
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from pesq import pesq

REPO = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
col = sys.argv[2] if len(sys.argv) > 2 else "pesq_ch96_peak09"
ref = pd.read_csv(io.BytesIO(subprocess.check_output(
    ["git", "show", "cjy/CJY-ideas:docs/ideas/evidence/i13_k4_locoformer/val_164/val_perclip.csv"], cwd=REPO)))
ref = ref.set_index("file")
val = REPO / "data" / "noise_reduction_challenge" / "validation"
rows = []
for f in sorted(out.glob("*.wav")):
    e = sf.read(str(f), dtype="float64")[0]
    c = sf.read(str(val / "clean" / f.name.replace("_noisy.wav", ".wav")), dtype="float64")[0]
    p = pesq(16000, c, e, "wb")
    rows.append((f.name, p, float(ref.loc[f.name, col]), int(np.max(np.abs(np.round(e * 32768))))))
d = pd.DataFrame(rows, columns=["file", "ours", "teammate", "peak_code"])
d["diff"] = d.ours - d.teammate
pd.set_option("display.width", 200)
print(d.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nn {len(d)}  mean ours {d.ours.mean():.4f}  teammate {d.teammate.mean():.4f}  max |diff| {d['diff'].abs().max():.4f}"
      f"  files > 0.01: {(d['diff'].abs() > 0.01).sum()}")
print("PORT CHECK", "PASS" if len(d) == 20 and (d["diff"].abs() <= 0.01).all() else "FAIL")
