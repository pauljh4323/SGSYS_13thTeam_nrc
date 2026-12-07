"""exp/r2-ext function + gradient check of the polar complex mask (configs/dl/gru_v8p2z9{a,b}.yaml; no metrics rows).
  1. Function: each polar model built from its config and warm-started from train.init_from (gru_v8p2z8w) by
     load_partial (new heads zero-initialised) gives the same output as gru_v8p2z8w on 20 stratified validation files
     (seed 0), through nrc.methods.gru_mask.enhance with the config's level settings (rms_norm) and a temporary
     checkpoint saved by save_weights. Pass: max |diff| <= 1e-6. Optional --ref: .npy of z8w outputs from the code
     before the polar change (mag path unchanged).
  2. Gradients: one training step of train_dpesq.dpesq_loss (config loss weights, torch-pesq) on 4 validation pairs
     (rms_norm'ed noisy): the gradients of the new head parameters are finite and non-zero, and after one Adam step
     (config lr) the heads are no longer zero.
Usage: python scripts/r2_polar_check.py --out <scratch dir> [--ref <npy>] [--data-root ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from _common import REPO_ROOT, load_config

from nrc.io import load_manifest, read_row, resolve_data_root, stratified_subset

CONFIGS = ("configs/dl/gru_v8p2z9a.yaml", "configs/dl/gru_v8p2z9b.yaml")
TOL = 1e-6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None, help=".npy of gru_v8p2z8w outputs on the 20 files (pre-change code)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args(argv)

    import torch
    from nrc.methods import gru_mask as method
    from nrc.models.gru_mask import GRUMask, count_params, load_partial, save_weights
    from nrc.tpesq import pesq_loss
    from train import loss_weights
    from train_dpesq import dpesq_loss, rms_norm_rows

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = resolve_data_root(args.data_root)
    df = stratified_subset(load_manifest(root, "validation"), args.n)
    noisy = [read_row(root, r, "noisy") for _, r in df.iterrows()]
    clean = [read_row(root, r, "clean") for _, r in df.iterrows()]
    ok = True

    def run(weights: str, params: dict) -> np.ndarray:
        kw = {k: params[k] for k in ("level_norm", "level_mode", "target_rms") if k in params}
        return np.stack([method.enhance(x, weights=weights, **kw) for x in noisy])

    base_cfg = load_config(CONFIGS[0])
    y_ref = run(base_cfg["train"]["init_from"], base_cfg["params"])
    if args.ref:
        d = float(np.max(np.abs(y_ref - np.load(args.ref))))
        print(f"gru_v8p2z8w now vs pre-change code: max |diff| {d:.3e} on {len(noisy)} files")
        ok &= d <= TOL

    for path in CONFIGS:
        cfg = load_config(path)
        name = Path(path).stem
        tcfg = cfg["train"]
        torch.manual_seed(int(tcfg["seed"]))
        model = GRUMask(**cfg["model"])
        ck = torch.load(REPO_ROOT / tcfg["init_from"], map_location="cpu", weights_only=True)
        at_init = load_partial(model, ck)
        heads = [k for k in at_init]
        n = count_params(model)
        tmp = out / f"{name}_init.pt"
        save_weights(tmp, model)
        mib = tmp.stat().st_size / 2 ** 20
        torch.load(tmp, map_location="cpu", weights_only=True)
        method._MODELS.clear()
        y = run(str(tmp), cfg["params"])
        d = float(np.max(np.abs(y - y_ref)))
        print(f"{name}: {n:,} params, {mib:.2f} MiB, model_cfg {model.config}; zero-init heads {heads}; "
              f"output vs gru_v8p2z8w max |diff| {d:.3e} ({'PASS' if d <= TOL else 'FAIL'}, tol {TOL:g}); "
              f"output length {y.shape[1]}, peak {np.abs(y).max():.3f}")
        ok &= d <= TOL

        # one training step
        lw, lam = loss_weights(tcfg), float(tcfg.get("lambda_pesq", 0.0))
        loss_fn = pesq_loss(1.0, 16000)
        c = torch.from_numpy(np.stack(clean[:4]).astype(np.float32))
        x = torch.from_numpy(rms_norm_rows(np.stack(noisy[:4]).astype(np.float64), float(cfg["params"]["target_rms"])))
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=float(tcfg["lr"]))
        opt.zero_grad()
        loss, terms, _, dropped, finite = dpesq_loss(model, loss_fn, c, x, lw, lam, need_mos=False)
        loss.backward()
        for k, p in model.named_parameters():
            if k in heads:
                gn = float(p.grad.norm()) if p.grad is not None else float("nan")
                good = np.isfinite(gn) and gn > 0
                print(f"  grad {k}: norm {gn:.3e} ({'ok' if good else 'FAIL'})")
                ok &= good
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 5.0)))
        opt.step()
        moved = {k: float(p.detach().abs().max()) for k, p in model.named_parameters() if k in heads}
        print(f"  step loss {loss.item():.5f} (cmag {terms['cmag']:.5f}, pesq {terms['pesq']:.5f}; finite {finite}, "
              f"dropped {dropped}); head max |param| after 1 Adam step: "
              + ", ".join(f"{k} {v:.2e}" for k, v in moved.items()))
        ok &= bool(finite) and all(v > 0 for v in moved.values())
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
