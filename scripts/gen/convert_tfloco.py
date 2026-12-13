"""exp/r2-k4loco: split the official TF-Locoformer DNS checkpoint into two plain state_dict shards (< 50 MB each).

Source: github.com/merlresearch/tf-locoformer @ 7a615460d347ff7334a13dbb831d16280da72cdc,
egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth (Git LFS, 59,972,116 B,
sha256 6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666, Apache-2.0).
The leading 'separator.' is stripped from every key; tensors are copied bit for bit (fp32, contiguous clones).
Shard 1 = conv + blocks 0-2, shard 2 = blocks 3-5 + deconv. src/nrc/ext/tflocoformer.load() merges them (strict=True).
Usage (env nrc): python scripts/gen/convert_tfloco.py <valid.loss.ave_5best.pth>
"""
import hashlib
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
SRC_SHA = "6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666"

src = Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest() == SRC_SHA, "unexpected source checkpoint"
state = torch.load(str(src), map_location="cpu", weights_only=True)
assert all(k.startswith("separator.") for k in state)
plain = {k[len("separator."):]: v.clone().contiguous() for k, v in state.items()}


def shard_of(k: str) -> int:
    if k.startswith("blocks."):
        return 1 if int(k.split(".")[1]) <= 2 else 2
    return 1 if k.startswith("conv.") else 2


for i in (1, 2):
    part = {k: v for k, v in plain.items() if shard_of(k) == i}
    out = REPO / "weights" / f"tfloco_dns_{i}.pt"
    torch.save(part, str(out))
    back = torch.load(str(out), map_location="cpu", weights_only=True)
    assert all(torch.equal(back[k], plain[k]) for k in part)
    print(out.name, len(part), "tensors", out.stat().st_size, "B", hashlib.sha256(out.read_bytes()).hexdigest())
print("total tensors", len(plain), "of", len(state))
