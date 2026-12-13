# TF-Locoformer (vendored, inference only)

- Code: https://github.com/merlresearch/tf-locoformer, commit 7a615460d347ff7334a13dbb831d16280da72cdc (HEAD on 2026-12-13),
  Apache-2.0 (`LICENSE.md` = upstream copy). Paper: K. Saijo, G. Wichern, F. G. Germain, Z. Pan, J. Le Roux,
  "TF-Locoformer: Transformer with Local Modeling by Convolution for Speech Separation and Enhancement," IWAENC 2024.
- `separator.py` = upstream `standalone/tflocoformer_separator.py` with these changes only (so no new runtime packages):
  - `rotary_embedding_torch.RotaryEmbedding` -> `.rope.RotaryEmbedding` (plain-PyTorch copy of the used subset of
    rotary-embedding-torch 0.9.2, MIT, by Phil Wang; einops replaced by reshape / repeat_interleave);
  - `packaging` version check removed (torch is pinned to 2.15);
  - deprecated `torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=True)` ->
    `torch.nn.attention.sdpa_kernel([MATH, EFFICIENT_ATTENTION, CUDNN_ATTENTION])` (same backend set; on CPU = math);
  - deprecated `@torch.cuda.amp.autocast(enabled=False)` -> `@torch.amp.autocast("cuda", enabled=False)`.
- `__init__.py` = ours (loader + `enhance()`), the same steps as the teammate kit (CJY-ideas a55d483, I13).
- Weights: upstream `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth` (Git LFS,
  59,972,116 B, sha256 6ffa518f...1666), split bit-exactly into `weights/tfloco_dns_1.pt` / `_2.pt`
  (`scripts/gen/convert_tfloco.py`; key prefix `separator.` removed).
