"""exp/r2-gate3 task 1: every candidate checkpoint loads with torch.load(weights_only=True); print step / dev score.
Fails loudly if a folder is missing, nested (best.pt not directly inside) or a file does not load.
Run (env nrc): python scripts/gen/r2_gate3_ckpt.py > logs/r2_gate3/ckpt.txt
"""
import hashlib
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from nrc.models import postfilt  # noqa: E402

DIRS = ["post_p2", "post_p2_s1", "post_p2_s3", "post_p2_s4", "post_p2_s5", "post_p3a", "post_p3b"]
bad = []
for d in DIRS:
    p = REPO / "outputs" / "ckpt" / d
    f = p / "best.pt"
    if not p.is_dir():
        bad.append(f"{d}: folder missing")
        continue
    if not f.is_file():
        nested = list(p.rglob("best.pt"))
        bad.append(f"{d}: no best.pt at top level" + (f" (nested: {[str(n.relative_to(p)) for n in nested]})" if nested else ""))
        continue
    ck = torch.load(str(f), map_location="cpu", weights_only=True)
    ex = ck.get("extra", {})
    if "step" not in ex:
        bad.append(f"{d}: no step in extra ({sorted(ex)})")
    m = postfilt.load(f)
    n = sum(t.numel() for t in m.parameters())
    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    print(f"{d}: OK  params {n}  size {f.stat().st_size} B  sha256 {sha}  config {ck['config']}  extra {ex}")
if bad:
    print("FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("all checkpoints load with weights_only=True")
