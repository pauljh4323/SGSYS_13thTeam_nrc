"""Convert the two pretrained checkpoints used by P2 into plain state_dict files under weights/ (dev tool, run once).

  data_ext/repos/MP-SENet/best_ckpt/g_best_dns            ["generator"] -> weights/mpsenet_dns.pt
  data_ext/models/zipenhancer/iic/speech_zipenhancer_ans_multiloss_16k_base/pytorch_model.bin
                                                          ["generator"] -> weights/zipenhancer.pt
The source checkpoints are read with weights_only=True when possible (both are plain tensor dicts); the written file is
re-read with weights_only=True and every tensor is checked bit-identical (torch.equal, same dtype / shape) to the
source, and the vendored module (nrc.ext.*) must load it with strict=True. Prints size and SHA-256 of each file.
Run: conda run -n nrc python scripts/convert_ext_weights.py
"""
from __future__ import annotations

import hashlib
import sys
from collections import OrderedDict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

JOBS = {
    "weights/mpsenet_dns.pt": REPO / "data_ext/repos/MP-SENet/best_ckpt/g_best_dns",
    "weights/zipenhancer.pt": REPO / "data_ext/models/zipenhancer/iic/speech_zipenhancer_ans_multiloss_16k_base/pytorch_model.bin",
}
LIMIT = 50 * 2 ** 20


def main() -> int:
    from nrc.ext import mpsenet, zipenhancer
    for rel, src in JOBS.items():
        ck = torch.load(str(src), map_location="cpu", weights_only=True)
        sd = OrderedDict((k, v.detach().clone().contiguous()) for k, v in ck["generator"].items())
        dst = REPO / rel
        torch.save(sd, str(dst))
        back = torch.load(str(dst), map_location="cpu", weights_only=True)
        assert list(back) == list(sd), "key order / set differs"
        for k, v in sd.items():
            w = back[k]
            assert w.dtype == v.dtype and w.shape == v.shape and torch.equal(w, v), k
        (mpsenet if "mpsenet" in rel else zipenhancer).load(dst)  # strict load into the vendored module
        size = dst.stat().st_size
        assert size < LIMIT, f"{rel}: {size} bytes >= 50 MB"
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        n = sum(v.numel() for v in sd.values() if v.is_floating_point())
        print(f"{rel}: {len(sd)} tensors, {n:,} float params, {size:,} bytes, sha256 {sha} "
              f"(source {src.relative_to(REPO).as_posix()} sha256 {hashlib.sha256(src.read_bytes()).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
