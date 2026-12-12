"""exp/r2-gate3: r2_gate3_infer --cands p2 vs the cached P2 outputs (outputs/r2post_p2) on the files written so far."""
import glob
import os
import sys

import numpy as np
import soundfile as sf

s = sys.argv[1] if len(sys.argv) > 1 else "validation"
fs = sorted(glob.glob(f"outputs/r2g3_p2/{s}/*.wav"))
d = [np.abs(sf.read(f, dtype="int16")[0].astype(int)
            - sf.read(f"outputs/r2post_p2/{s}/{os.path.basename(f)}", dtype="int16")[0]).max() for f in fs]
print(f"{s}: {len(fs)} files; max |diff| vs cached P2 {max(d)} LSB; files with any diff {sum(x > 0 for x in d)}")
