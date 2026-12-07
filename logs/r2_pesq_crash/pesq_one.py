"""Worker: one pesq(16000, clean, enhanced, 'wb') call; prints repr(score) or EXC:<msg>."""
import sys

import numpy as np
import soundfile as sf
from pesq import pesq

clean, _ = sf.read(sys.argv[1], dtype="float64")
enh, _ = sf.read(sys.argv[2], dtype="float64")
gain = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
if gain != 1.0:
    enh = np.round(enh * gain * 32768.0).clip(-32768, 32767) / 32768.0
try:
    print(repr(float(pesq(16000, clean, enh, "wb"))), flush=True)
except Exception as e:  # noqa: BLE001
    print(f"EXC:{type(e).__name__}:{e}", flush=True)
