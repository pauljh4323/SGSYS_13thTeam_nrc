# GAP-URGENet Predictor (vendored, inference only)

- Paper: X. Rong, Y. Wang, Z. Wang, J. Lu, "GAP-URGENet: A Generative-Predictive Fusion Framework for Universal Speech Enhancement",
  arXiv:2604.01832 (ICASSP 2026 URGENT Challenge track 1).
- Code: https://github.com/Xiaobin-Rong/gap-urgenet, commit fbf467378fbfd27dd8fd8d0318c05a98eb926705 (2026-08-08), MIT licence
  (LICENSE in this folder, copied unchanged). `models/predictor/tfgridnet.py` is the authors' adaptation of ESPnet's
  `espnet2/enh/separator/tfgridnetv3_separator.py`, Apache-2.0 (LICENSE_espnet = the repo's licenses/LICENSE_espnet, unchanged).
- Weights: https://huggingface.co/Xiaobin-Rong/gap-urgenet revision f1916ff86b83777e2c3e7ecae8752a04b8d88d41, `Predictor.pt`
  (sha256 1e58c270c12ab953e4df32a34e4b580f780d016bee9bf5580684d6c982f77866, fp32, 22,087,196 params, keys `model` + `cfg`).
  Converted by `scripts/convert_gap_weights.py` to `weights/gap_predictor_fp16.pt`: plain state_dict, every tensor cast to
  float16 (strict key match checked; upstream loads with strict=False), loaded with `weights_only=True` and cast back to float32.

## Files and changes
| file | upstream | change |
|---|---|---|
| `tfgridnet.py` | `models/predictor/tfgridnet.py` | removed imports `omegaconf`, `espnet2...AbsSeparator` (unused), `espnet2...get_layer`; `get_layer(activation)()` -> `nn.PReLU()` (what espnet's get_layer('prelu') returns); `torch.istft(..., length=n_samples)` added (upstream: 48000 // 256 frames -> 47872 samples, last 128 zero-padded); `from_pretrained` (torch.load without weights_only) and the `__main__` ptflops demo removed. Classes otherwise unchanged. |
| `__init__.py` | own | CONFIG (= Predictor.pt cfg), loader, `enhance()` = predictive branch at 16 kHz (`predictor(x, sr=16000)`), 16-bit write as ext_infer |

Not vendored: generative branch (DeWavLM-Omni, Adapter, Vocoder), PostNet, training code.
