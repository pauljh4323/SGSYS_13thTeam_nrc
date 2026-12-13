"""exp/r2-k4loco: vendored TF-Locoformer (src/nrc/ext/tflocoformer) vs the upstream module with the real packages.

Builds the upstream standalone/tflocoformer_separator.py (MERL 7a61546) with rotary-embedding-torch 0.9.2 + einops 0.8.2
(unpacked wheels, test only, not installed) from the original checkpoint, and our vendored model from the two shards,
then compares the enhanced waveforms on validation files (the same enhance() steps for both).
Usage (env nrc): python scripts/gen/r2_k4_vendor_check.py <upstream dir with separator.py> <wheel dir> <orig .pth> N
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
up_dir, whl, orig, n = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, str(whl))
sys.path.insert(0, str(REPO / "src"))
spec = importlib.util.spec_from_file_location("upstream_sep", up_dir / "separator.py")
up = importlib.util.module_from_spec(spec)
spec.loader.exec_module(up)
from nrc.ext import tflocoformer as ours  # noqa: E402

torch.set_num_threads(4)
kw = dict(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft", n_heads=4,
          flash_attention=False, ffn_type=["swiglu_conv1d", "swiglu_conv1d"], ffn_hidden_dim=[384, 384],
          conv1d_kernel=4, conv1d_shift=1, dropout=0.0, eps=1e-5)
m_up = up.TFLocoformerSeparator(**kw)
st = torch.load(str(orig), map_location="cpu", weights_only=True)
m_up.load_state_dict({".".join(k.split(".")[1:]): v for k, v in st.items()}, strict=True)
m_up.eval()
m_ours = ours.load(REPO / "weights" / "tfloco_dns.pt")
sd_o = m_ours.state_dict()
print("state_dict keys equal:", set(sd_o) == set(m_up.state_dict()),
      "tensors equal:", all(torch.equal(sd_o[k], m_up.state_dict()[k]) for k in sd_o))


@torch.inference_mode()
def run(model, x):
    xt = torch.from_numpy(np.asarray(x, np.float32))[None]
    w = torch.hann_window(256)
    spec = torch.stft(xt, 256, 128, window=w, return_complex=True)
    out = model(spec.transpose(1, 2))[:, 0].transpose(1, 2)
    return torch.istft(out, 256, 128, window=w, length=xt.shape[-1])[0].double().numpy()


files = sorted((REPO / "data" / "noise_reduction_challenge" / "validation" / "noisy").glob("*.wav"))[:n]
worst = 0.0
for f in files:
    x = sf.read(str(f), dtype="float64")[0]
    a, b = run(m_up, x), ours.enhance(x, REPO / "weights" / "tfloco_dns.pt")
    d = float(np.max(np.abs(a - b)))
    worst = max(worst, d)
    print(f"{f.name}: max |upstream - vendored| = {d:.3e}  (bit-identical: {np.array_equal(a, b)})")
print(f"worst {worst:.3e} ({worst * 32768:.4f} LSB of 16-bit)")
