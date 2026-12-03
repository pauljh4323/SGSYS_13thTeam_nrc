"""Fine-tune a GRU magnitude-mask model with a differentiable PESQ loss (torch-pesq via nrc.tpesq; exp/r2-dpesq).

Config: configs/dl/gru_v8p*.yaml. Warm start from train.init_from (gru_v5b), the same remix batch stream as
scripts/train.py / train_mgan.py (data.batch(rng, B) per step), then per batch:
  loss = w_cmag * cmag + w_mrstft * MR-STFT + w_sisdr * (-SI-SDR)          (train_mgan.g_regression, train.batch_loss ops)
       + lambda_pesq * mean_b [0.1 d_symm + 0.0309 d_asymm](clean_b, est_b)  (= torch_pesq.PesqLoss(1.0).forward)
The PESQ term is skipped when lambda_pesq == 0, so the loss is then bit-identical to train.batch_loss.
Rows whose clean or estimate is digital silence (max|x| < 1e-8) are dropped from the PESQ term (0/0 in the level
alignment -> NaN, logs/r2_dpesq_proxy.log); a non-finite PESQ term skips that term for the step (counted; > 5 per
epoch aborts). Adam, constant lr, grad clip. Every val_every epochs: val PESQ (pesq 0.0.4 on 16-bit output, selection)
+ SNR on the full validation split, and train64_pesq on a fixed 64-file stratified train subset (seed 0, original
mixtures) so the train/val gap is visible. Checkpoints in --ckpt-dir: best.pt (inference weights only, loads with
weights_only=True), last.pt (full state incl. RNG, every epoch; resume via train_mgan.restore_torch_rng),
train_log.csv (one row per epoch). Early stop after patience_val_points val points without a val PESQ gain.
exp/r2-dmix: train.rms_norm_target (gru_v8p2z1/z2) turns on train-time rms_norm in RemixData (gain augmentation off)
and makes validation + train64 match inference level_mode "rms_norm": each noisy file is scaled by
g = target / max(rms, RMS_EPS) (float64, then float32) and each output is scaled down as a whole if its peak > 0.99.
The config's inference params must then be level_mode rms_norm with the same target_rms. train.remix.p_dm > 0 turns
on dynamic mixing (nrc.data.remix). Both unset: unchanged behaviour (bit-identical loss stream).
train.remix.p_speed / p_eq (gru_v8p2z3a/b) turn on clean-side speed perturbation / random EQ (nrc.data.remix).
exp/r2-ext (gru_v8p2z6a/b; all default off = unchanged behaviour):
- train.ext_mix {package, ...}: external clean + noise mixing (nrc.data.remix ext_mix, nrc.data.extpool); --ext-package
  overrides the package path.
- train.select_sets (default [validation]): the selection metric sel_pesq is the unweighted mean of the per-set PESQ
  means (e.g. validation, gen_unseen_dev, gen_multi_dev); it drives best.pt and the patience counter. Each set's PESQ
  is logged (val_pesq, gu_dev_pesq, gm_dev_pesq, gu2_dev_pesq); train64 as before.
- train.ema_decay d: an EMA of the weights (ema = d ema + (1 - d) w after every optimizer step, buffers copied,
  initialised from init_from); validation and best.pt use the EMA weights; last.pt stores it for resume.
- train.steps_per_epoch: fixed steps per epoch (default ceil(len(train) / batch_size)).
exp/r2-final (gru_v8p2z12b; both default off = constant lr, unchanged behaviour):
- train.lr_schedule {type: sgdr, cycle_epochs C, lr_max, lr_min}: cosine annealing with warm restarts (Loshchilov &
  Hutter 2017, T_mult = 1). Per optimizer step s (global, 0-based): t = s mod (C * steps_per_epoch),
  lr = lr_min + (lr_max - lr_min) (1 + cos(pi t / (T - 1))) / 2 with T = C * steps_per_epoch, so the first step of a
  cycle uses lr_max and its last step lr_min. Stateless (from the step counter), so --resume continues exactly.
- train.swa {last_cycles K}: stochastic weight averaging (Izmailov et al. 2018) of the weights at the end of each of
  the last K cycles (equal weights; float32 running mean m += (w - m) / n, stored in last.pt for resume). Buffers
  (feat / aux normalisation statistics, fixed during fine-tuning) must be equal in every snapshot. The model must use
  GroupNorm (no BatchNorm statistics to recompute). After each snapshot <ckpt-dir>/swa.pt (inference weights, loads with
  weights_only=True) is rewritten; after the last epoch the SWA weights are scored on the selection sets
  (<ckpt-dir>/swa_eval.json). best.pt (selection) and last.pt are kept as before. Requires sgdr, epochs = a multiple of
  C, K <= epochs / C, no early stop (patience_val_points unset) and no EMA.
- train.select_sets may also include gen_unseen3_dev (CochlScene / TAU dev noise; log column gu3_dev_pesq).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _common import REPO_ROOT, load_config

from nrc.io import load_manifest, read_row, resolve_data_root, split_root, stratified_subset
from train import _atomic_save, _enhance_batch, loss_weights
from train_mgan import _val_item, g_regression, restore_torch_rng, validate

from nrc.methods.gru_mask import OUT_PEAK, RMS_EPS

LOG_FIELDS = ("epoch", "step", "loss", "l_cmag", "l_mrstft", "l_sisdr", "l_pesq", "tpesq_mos", "pesq_rows_dropped",
              "pesq_nonfinite", "train64_pesq", "val_pesq", "val_snr", "gap", "val_failed", "lr", "epoch_s", "val_s",
              "best_pesq", "early_stop", "gu_dev_pesq", "gm_dev_pesq", "sel_pesq", "gu2_dev_pesq", "gu3_dev_pesq")
SET_COLUMNS = {"validation": "val_pesq", "gen_unseen_dev": "gu_dev_pesq", "gen_multi_dev": "gm_dev_pesq",
               "gen_unseen2_dev": "gu2_dev_pesq",  # gen_unseen2_dev: exp/r2-ext z10 (WHAM! / US8K / FSD50K dev noise)
               "gen_unseen3_dev": "gu3_dev_pesq"}  # gen_unseen3_dev: exp/r2-final z12 (CochlScene / TAU dev noise)
SILENT = 1e-8
MAX_NONFINITE = 5
TRAIN_SUBSET = 64


# ---------------------------------------------------------------- SGDR + SWA (exp/r2-final, gru_v8p2z12b)
def sgdr_lr(step: int, cycle_steps: int, lr_max: float, lr_min: float) -> float:
    """lr of optimizer step `step` (0-based, global): cosine from lr_max (first step of a cycle) to lr_min (last)."""
    t = step % cycle_steps
    frac = t / (cycle_steps - 1) if cycle_steps > 1 else 1.0
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))


def parse_schedule(tcfg: dict, epochs: int, patience, ema_d, conv_norm: str) -> tuple[dict | None, dict | None]:
    """(lr_schedule, swa) from the train config, validated; (None, None) = constant lr, no SWA."""
    sched, swa = tcfg.get("lr_schedule"), tcfg.get("swa")
    if sched is not None:
        unknown = set(sched) - {"type", "cycle_epochs", "lr_max", "lr_min"}
        if unknown or sched.get("type") != "sgdr":
            raise ValueError(f"train.lr_schedule: only type sgdr with cycle_epochs / lr_max / lr_min ({sched})")
        sched = {"type": "sgdr", "cycle_epochs": int(sched["cycle_epochs"]), "lr_max": float(sched["lr_max"]),
                 "lr_min": float(sched["lr_min"])}
        if sched["cycle_epochs"] < 1 or not 0.0 <= sched["lr_min"] < sched["lr_max"]:
            raise ValueError(f"train.lr_schedule: need cycle_epochs >= 1 and 0 <= lr_min < lr_max ({sched})")
    if swa is not None:
        if set(swa) - {"last_cycles"}:
            raise ValueError(f"train.swa: only last_cycles ({swa})")
        swa = {"last_cycles": int(swa["last_cycles"])}
        if sched is None:
            raise ValueError("train.swa needs train.lr_schedule (sgdr): snapshots are taken at cycle ends")
        n_cycles, rem = divmod(epochs, sched["cycle_epochs"])
        if rem or not 1 <= swa["last_cycles"] <= n_cycles:
            raise ValueError(f"train.swa: epochs {epochs} must be a multiple of cycle_epochs "
                             f"{sched['cycle_epochs']} and 1 <= last_cycles <= {n_cycles}")
        if patience is not None or ema_d is not None:
            raise ValueError("train.swa: early stop (patience_val_points) and ema_decay must be off")
        if conv_norm != "group":
            raise ValueError(f"train.swa: conv_norm {conv_norm!r} would need BatchNorm statistics recomputed")
        swa["epochs"] = [sched["cycle_epochs"] * c for c in range(n_cycles - swa["last_cycles"] + 1, n_cycles + 1)]
    return sched, swa


def swa_update(acc: dict | None, state: dict, param_keys: set[str]) -> dict:
    """Add one snapshot (a state dict) to the running SWA mean. acc = {"n", "mean": {param: float32 cpu},
    "buffers": {buffer: cpu tensor}}; parameters are averaged with equal weights, buffers must be equal."""
    state = {k: v.detach().cpu() for k, v in state.items()}
    if acc is None:
        return {"n": 1, "mean": {k: v.clone().float() for k, v in state.items() if k in param_keys},
                "buffers": {k: v.clone() for k, v in state.items() if k not in param_keys}}
    if set(acc["mean"]) | set(acc["buffers"]) != set(state):
        raise ValueError("SWA snapshot keys differ")
    for k, v in acc["buffers"].items():
        if not torch_equal(v, state[k]):
            raise ValueError(f"SWA: buffer {k} changed between snapshots")
    n = acc["n"] + 1
    for k, m in acc["mean"].items():
        m.add_((state[k].float() - m) / n)
    acc["n"] = n
    return acc


def swa_state(acc: dict, like: dict) -> dict:
    """The averaged state dict, with the dtypes of `like` (a model state dict)."""
    out = {k: v.to(like[k].dtype) for k, v in acc["mean"].items()}
    out.update(acc["buffers"])
    return out


def torch_equal(a, b) -> bool:
    import torch
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


def pesq_term(loss_fn, clean_t, est_wave):
    """(PESQ loss over non-silent rows (scalar tensor or None), detached MOS of those rows (np), rows dropped).
    loss = mean_b (0.1 d_symm + 0.0309 d_asymm) = PesqLoss(1.0).forward(clean, est).mean(); MOS uses the same raw
    distances as PesqLoss.mos."""
    import torch
    with torch.no_grad():
        keep = (clean_t.abs().amax(-1) >= SILENT) & (est_wave.abs().amax(-1) >= SILENT)
    dropped = int((~keep).sum())
    if not bool(keep.any()):
        return None, np.array([]), dropped
    if dropped:
        clean_t, est_wave = clean_t[keep], est_wave[keep]
    d_symm, d_asymm = loss_fn.raw(clean_t, est_wave)
    per = 0.1 * d_symm + 0.0309 * d_asymm
    with torch.no_grad():
        mos = 0.999 + 4 / (1 + torch.exp(-1.3669 * (4.5 - per) + 3.8224))
    return per.mean(), mos.detach().cpu().double().numpy(), dropped


def dpesq_loss(model, loss_fn, clean_t, noisy_t, lw: dict, lam: float, need_mos: bool = True):
    """Total loss, raw terms, MOS of the batch (np), rows dropped, PESQ term finite?"""
    import torch
    loss, terms, est = g_regression(model, clean_t, noisy_t, lw)
    terms["pesq"], mos, dropped, finite = float("nan"), np.array([]), 0, True
    if lam > 0:
        pl, mos, dropped = pesq_term(loss_fn, clean_t, est)
        if pl is not None:
            finite = bool(torch.isfinite(pl))
            if finite:
                loss = loss + lam * pl
                terms["pesq"] = pl.item()
    elif need_mos:
        with torch.no_grad():
            pl, mos, dropped = pesq_term(loss_fn, clean_t, est.detach())
            terms["pesq"] = float("nan") if pl is None else pl.item()
    return loss, terms, mos, dropped, finite


def grad_norm(model, loss) -> float:
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads if g is not None)))


def calibrate(model, loss_fn, data, rng, lw_ref: dict, bs: int, n_batches: int, device) -> dict:
    """Ratio ||grad(regression loss with lw_ref)|| / ||grad(PESQ term)|| at the current weights, per batch."""
    import torch
    reg, pq = [], []
    for _ in range(n_batches):
        clean_b, noisy_b = data.batch(rng, bs)
        clean_t, noisy_t = torch.from_numpy(clean_b).to(device), torch.from_numpy(noisy_b).to(device)
        loss, _, est = g_regression(model, clean_t, noisy_t, lw_ref)
        pl, _, _ = pesq_term(loss_fn, clean_t, est)
        reg.append(grad_norm(model, loss))
        pq.append(grad_norm(model, pl))
    reg, pq = np.array(reg), np.array(pq)
    return {"reg": reg, "pesq": pq, "ratio": reg / pq, "lambda": float(np.mean(reg / pq))}


def rms_norm_rows(noisy64: np.ndarray, target: float) -> np.ndarray:
    """Per file, as methods.gru_mask.enhance (level_mode rms_norm): (x * target / max(rms(x), RMS_EPS)) -> float32."""
    out = np.empty(noisy64.shape, np.float32)
    for r, x in enumerate(noisy64):
        rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
        out[r] = (x * (float(target) / max(rms, RMS_EPS))).astype(np.float32)
    return out


def enhance_rmsn(model, noisy_n: np.ndarray, device, batch) -> np.ndarray:
    """Model on rms-normalised inputs (rms_norm_rows); each output scaled down as a whole if its peak > OUT_PEAK."""
    model.eval()
    est = _enhance_batch(model, noisy_n, device, batch)
    model.train()
    pk = np.abs(est).max(axis=1)
    for r in np.flatnonzero(pk > OUT_PEAK):
        est[r] = est[r] * (OUT_PEAK / pk[r])
    return est


def validate_rmsn(model, val, device, batch, pool) -> tuple[float, float, int]:
    """train_mgan.validate on rms-normalised inputs with the inference output peak cap (= level_mode rms_norm)."""
    est = enhance_rmsn(model, val["noisy"], device, batch)
    res = np.array(list(pool.map(_val_item, zip(val["clean"], est), chunksize=4)), float)
    p, s = res[:, 0], res[:, 1]
    ok = np.isfinite(p)
    return (float(p[ok].mean()) if ok.any() else float("nan")), float(np.nanmean(s)), int((~ok).sum())


def rms_target(cfg: dict) -> float | None:
    """train.rms_norm_target, checked against the inference params (level_mode rms_norm, same target_rms)."""
    t = cfg["train"].get("rms_norm_target")
    if t is None:
        return None
    t, pr = float(t), cfg.get("params", {})
    if not (pr.get("level_norm") and pr.get("level_mode") == "rms_norm" and float(pr.get("target_rms", -1)) == t):
        raise ValueError(f"train.rms_norm_target {t} needs params level_norm true, level_mode rms_norm, target_rms {t}")
    return t


def _fmt(v, nd=6):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ckpt-dir", default=None, help="default outputs/ckpt/<config name>")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps (smoke; prints every step)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--val-subset", type=int, default=None, help="stratified val subset (seed 0)")
    ap.add_argument("--train-subset", type=int, default=TRAIN_SUBSET, help="train64 PESQ subset size")
    ap.add_argument("--pesq-jobs", type=int, default=os.cpu_count() or 1, help="PESQ processes (val + train64)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--ext-package", default=None, help="ext_mix package dir (overrides train.ext_mix.package)")
    args = ap.parse_args(argv)

    import torch
    from nrc.data.remix import RemixData
    from nrc.models.gru_mask import GRUMask, count_params, load_partial, save_weights
    from nrc.tpesq import pesq_loss

    cfg = load_config(args.config)
    mcfg, tcfg = cfg.get("model", {}), cfg["train"]
    lw, lam = loss_weights(tcfg), float(tcfg.get("lambda_pesq", 0.0))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.threads:
        torch.set_num_threads(args.threads)
    seed = int(tcfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    root = resolve_data_root(args.data_root)
    t0 = time.perf_counter()
    train_df = load_manifest(root, "train")
    rms_t = rms_target(cfg)
    remix_kw = dict(tcfg.get("remix", {}))
    if rms_t is not None:
        remix_kw["rms_norm_target"] = rms_t
    if tcfg.get("ext_mix") is not None:
        remix_kw["ext_mix"] = dict(tcfg["ext_mix"])
        if args.ext_package:
            remix_kw["ext_mix"]["package"] = args.ext_package
    elif args.ext_package:
        raise ValueError("--ext-package given but the config has no train.ext_mix")
    data = RemixData.from_manifest(root, train_df, REPO_ROOT / "logs" / "noise_check.csv", **remix_kw)
    run_val = validate if rms_t is None else validate_rmsn

    def load_set(df, base=root):
        if rms_t is not None:
            d = {k: np.stack([read_row(base, r, k).astype(np.float64) for _, r in df.iterrows()])
                 for k in ("clean", "noisy")}
            d["noisy"] = rms_norm_rows(d["noisy"], rms_t)
            return d
        return {k: np.stack([read_row(base, r, k).astype(np.float32 if k == "noisy" else np.float64)
                             for _, r in df.iterrows()]) for k in ("clean", "noisy")}
    val = load_set(stratified_subset(load_manifest(root, "validation"), args.val_subset))
    tr64 = load_set(stratified_subset(train_df, args.train_subset))
    sel_sets = list(tcfg.get("select_sets") or ["validation"])
    if sel_sets[0] != "validation" or len(set(sel_sets)) != len(sel_sets) or not set(sel_sets) <= set(SET_COLUMNS):
        raise ValueError(f"train.select_sets must start with validation and use {list(SET_COLUMNS)}, got {sel_sets}")
    extra = {s: load_set(stratified_subset(load_manifest(root, s), args.val_subset), split_root(root, s))
             for s in sel_sets[1:]}
    if extra:
        print("selection sets: " + ", ".join(f"{s} {len(d['clean'])}" for s, d in
                                             [("validation", val), *extra.items()]) + " (unweighted mean)")
    if data.ext is not None:
        print(data.ext.summary() + f"; p_libri {data.ext_p_libri}, p_ext_noise {data.ext_p_noise}, snr "
              f"{data.ext_snr_db} dB, p_second {data.ext_p_second} at {data.ext_rel_db} dB", flush=True)
    print(f"data: train {len(data)} x {data.length} samples, val {len(val['clean'])}, train subset "
          f"{len(tr64['clean'])}, load {time.perf_counter() - t0:.1f}s, device {device}, pesq jobs {args.pesq_jobs}")
    print(f"data options: rms_norm_target {rms_t} (train + val/train64), gain augmentation "
          f"{'off' if rms_t is not None else data.gain_mode + ' ' + str(data.gain_db)}, dynamic mixing p_dm {data.p_dm}"
          + (f" (snr {data.dm_snr_db} dB, p_second {data.dm_p_second}, rel {data.dm_second_rel_db} dB)"
             if data.p_dm > 0 else "")
          + f", clean aug: speed p {data.p_speed}" + (f" {data.speed_range}" if data.p_speed > 0 else "")
          + f", eq p {data.p_eq}" + (f" (low {data.eq_low_hz} Hz, high {data.eq_high_hz} Hz, gain {data.eq_gain_db} dB)"
                                     if data.p_eq > 0 else ""), flush=True)

    model = GRUMask(**mcfg).to(device)
    if model.mask_type not in ("mag", "polar"):
        raise ValueError("train_dpesq supports magnitude- and polar-mask models only")
    loss_fn = pesq_loss(1.0, 16000).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg.get("lr", 5e-5)))
    ema_d = float(tcfg["ema_decay"]) if tcfg.get("ema_decay") else None
    if ema_d is not None and not 0.0 < ema_d < 1.0:
        raise ValueError(f"train.ema_decay must be in (0, 1), got {ema_d}")
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else REPO_ROOT / "outputs" / "ckpt" / cfg["name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path, log_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt", ckpt_dir / "train_log.csv"
    start_epoch, step, best, best_epoch, since_best = 0, 0, -math.inf, -1, 0
    if args.resume and last_path.is_file():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step, best, best_epoch = ck["epoch"], ck["step"], ck["best_pesq"], ck["best_epoch"]
        since_best = int(ck.get("since_best", 0))
        if ck.get("early_stopped"):
            print(f"{last_path} is early-stopped (epoch {start_epoch}, best {best:.4f} ep {best_epoch}); nothing to do")
            return 0
        rng.bit_generator.state = ck["np_rng"]
        restore_torch_rng(ck)
        if ema_d is not None and ck.get("ema") is None:
            raise ValueError(f"{last_path} has no EMA state but train.ema_decay is set")
        print(f"resumed from {last_path}: epoch {start_epoch}, step {step}, best {best:.4f} (ep {best_epoch})")
    else:
        init_path = REPO_ROOT / tcfg["init_from"]
        ck = torch.load(init_path, map_location=device, weights_only=True)
        # strict except new zero-initialised heads the checkpoint lacks (polar phase/gain heads on a "mag" init)
        at_init = load_partial(model, ck)
        print(f"init from {init_path.name} (epoch {ck.get('epoch')}, pesq {ck.get('pesq')}); "
              + (f"heads at zero init: {at_init}; " if at_init else "") +
              f"{count_params(model):,} params; fresh optimizer")
    ema = None
    if ema_d is not None:
        ema = copy.deepcopy(model)
        ema.requires_grad_(False)
        if args.resume and last_path.is_file():
            ema.load_state_dict(ck["ema"])
        print(f"EMA of weights on: decay {ema_d} (validation and best.pt use the EMA weights)")
    eval_model = model if ema is None else ema

    bs = int(tcfg.get("batch_size", 16))
    steps_per_epoch = int(tcfg.get("steps_per_epoch") or math.ceil(len(data) / bs))
    clip, epochs, val_every = float(tcfg.get("grad_clip", 5.0)), int(tcfg["epochs"]), int(tcfg.get("val_every", 1))
    patience = int(tcfg["patience_val_points"]) if tcfg.get("patience_val_points") else None
    sched, swa_cfg = parse_schedule(tcfg, epochs, patience, ema_d, model.config.get("conv_norm", "group"))
    cycle_steps = sched["cycle_epochs"] * steps_per_epoch if sched else None
    param_keys = {k for k, _ in model.named_parameters()}
    swa_acc = None
    if swa_cfg is not None and args.resume and last_path.is_file():
        swa_acc = ck.get("swa")
    swa_path = ckpt_dir / "swa.pt"
    lr_text = ("(constant)" if sched is None else
               f"SGDR: cosine {sched['lr_max']:.1e} -> {sched['lr_min']:.1e} per {sched['cycle_epochs']}-epoch cycle "
               f"({cycle_steps} steps), warm restarts")
    print(f"loss = {lw['cmag']} cmag + {lw['mrstft']} MR-STFT + {lw['sisdr']} (-SI-SDR) + {lam} PESQ; "
          f"lr {opt.param_groups[0]['lr']:.1e} {lr_text}; {epochs} epochs x {steps_per_epoch} steps", flush=True)
    if swa_cfg is not None:
        print(f"SWA: mean of the weights at the end of epochs {swa_cfg['epochs']} (last {swa_cfg['last_cycles']} "
              f"cycles) -> {swa_path}; snapshots so far {0 if swa_acc is None else swa_acc['n']}", flush=True)
    new_log = not log_path.is_file()
    model.train()
    vb = int(tcfg.get("val_batch", 16))
    with ProcessPoolExecutor(max_workers=max(1, args.pesq_jobs)) as pool, \
            open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.DictWriter(logf, fieldnames=LOG_FIELDS)
        if new_log:
            log.writeheader()
        for epoch in range(start_epoch, epochs):
            te, stop, early = time.perf_counter(), False, False
            acc = {k: [] for k in ("loss", "cmag", "mrstft", "sisdr", "pesq", "mos")}
            dropped_n, nonfinite_n = 0, 0
            for _ in range(steps_per_epoch):
                clean_b, noisy_b = data.batch(rng, bs)
                clean_t, noisy_t = torch.from_numpy(clean_b).to(device), torch.from_numpy(noisy_b).to(device)
                ts = time.perf_counter()
                loss, terms, mos, dropped, finite = dpesq_loss(model, loss_fn, clean_t, noisy_t, lw, lam)
                if not finite:
                    nonfinite_n += 1
                    print(f"warning: non-finite PESQ term at step {step + 1}; term skipped", flush=True)
                    if nonfinite_n > MAX_NONFINITE:
                        raise RuntimeError(f"more than {MAX_NONFINITE} non-finite PESQ terms in epoch {epoch + 1}")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step + 1}: {terms}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                if sched is not None:
                    lr_now = sgdr_lr(step, cycle_steps, sched["lr_max"], sched["lr_min"])
                    for g in opt.param_groups:
                        g["lr"] = lr_now
                opt.step()
                if ema is not None:
                    with torch.no_grad():
                        for pe, p in zip(ema.parameters(), model.parameters()):
                            pe.mul_(ema_d).add_(p.detach(), alpha=1.0 - ema_d)
                        for be, b in zip(ema.buffers(), model.buffers()):
                            be.copy_(b)
                dropped_n += dropped
                acc["loss"].append(loss.item())
                for k in ("cmag", "mrstft", "sisdr", "pesq"):
                    acc[k].append(terms[k])
                acc["mos"] += mos.tolist()
                step += 1
                if args.max_steps is not None:
                    print(f"  step {step}: loss {loss.item():.6f} (cmag {terms['cmag']:.5f} mrstft {terms['mrstft']:.5f} "
                          f"sisdr {terms['sisdr']:.4f} pesq {terms['pesq']:.5f}) tpesq_mos {np.mean(mos):.4f} "
                          f"dropped {dropped} [{time.perf_counter() - ts:.3f}s]", flush=True)
                    if step >= args.max_steps:
                        stop = True
                        break
            epoch_s = time.perf_counter() - te
            pesq_v = snr_v = tr_v = sel_v = float("nan")
            set_pesq = {}
            failed, val_s = "", 0.0
            if (epoch + 1) % val_every == 0 or epoch + 1 == epochs or stop:
                tv = time.perf_counter()
                pesq_v, snr_v, failed = run_val(eval_model, val, device, vb, pool)
                set_pesq = {"validation": pesq_v}
                for s, d in extra.items():
                    set_pesq[s], _, f_s = run_val(eval_model, d, device, vb, pool)
                    failed += f_s
                sel_v = float(np.mean([set_pesq[s] for s in sel_sets]))
                tr_v, _, _ = run_val(eval_model, tr64, device, vb, pool)
                val_s = time.perf_counter() - tv
                if math.isfinite(sel_v):
                    if sel_v > best:
                        best, best_epoch, since_best = sel_v, epoch + 1, 0
                        tmp = best_path.with_suffix(".pt.tmp")
                        meta = {} if not extra and ema is None else {
                            "select_sets": ",".join(sel_sets), "ema_decay": ema_d,
                            **{SET_COLUMNS[s]: v for s, v in set_pesq.items()}}
                        save_weights(tmp, eval_model, epoch=best_epoch, pesq=best, config=cfg["name"], **meta)
                        os.replace(tmp, best_path)
                    else:
                        since_best += 1
                    early = patience is not None and since_best >= patience
            if swa_cfg is not None and not stop and epoch + 1 in swa_cfg["epochs"]:
                swa_acc = swa_update(swa_acc, model.state_dict(), param_keys)
                swa_model = copy.deepcopy(model)
                swa_model.load_state_dict(swa_state(swa_acc, model.state_dict()))
                done = [e for e in swa_cfg["epochs"] if e <= epoch + 1]
                tmp = swa_path.with_suffix(".pt.tmp")
                save_weights(tmp, swa_model, epoch=epoch + 1, pesq=float("nan"), config=cfg["name"],
                             swa_n=swa_acc["n"], swa_epochs=",".join(map(str, done)))
                os.replace(tmp, swa_path)
                del swa_model
                print(f"SWA snapshot {swa_acc['n']}/{len(swa_cfg['epochs'])} at epoch {epoch + 1} "
                      f"(lr {opt.param_groups[0]['lr']:.2e}) -> {swa_path}", flush=True)
            _atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch + 1,
                          "step": step, "best_pesq": best, "best_epoch": best_epoch, "since_best": since_best,
                          "early_stopped": early, "np_rng": rng.bit_generator.state,
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                          "ema": None if ema is None else ema.state_dict(), "cfg": cfg, "swa": swa_acc}, last_path)
            mean = {k: (float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else float("nan"))
                    for k, v in acc.items()}
            row = {"epoch": epoch + 1, "step": step, "loss": _fmt(mean["loss"]), "l_cmag": _fmt(mean["cmag"]),
                   "l_mrstft": _fmt(mean["mrstft"]), "l_sisdr": _fmt(mean["sisdr"]), "l_pesq": _fmt(mean["pesq"]),
                   "tpesq_mos": _fmt(mean["mos"], 4), "pesq_rows_dropped": dropped_n, "pesq_nonfinite": nonfinite_n,
                   "train64_pesq": _fmt(tr_v, 4), "val_pesq": _fmt(pesq_v, 4), "val_snr": _fmt(snr_v, 3),
                   "gap": _fmt(tr_v - pesq_v, 4), "val_failed": failed, "lr": f"{opt.param_groups[0]['lr']:.2e}",
                   "epoch_s": f"{epoch_s:.1f}", "val_s": f"{val_s:.1f}",
                   "best_pesq": f"{best:.4f}" if best > -math.inf else "", "early_stop": "1" if early else "",
                   "gu_dev_pesq": _fmt(set_pesq.get("gen_unseen_dev", float("nan")), 4),
                   "gm_dev_pesq": _fmt(set_pesq.get("gen_multi_dev", float("nan")), 4),
                   "sel_pesq": _fmt(sel_v, 4) if extra else "",
                   "gu2_dev_pesq": _fmt(set_pesq.get("gen_unseen2_dev", float("nan")), 4),
                   "gu3_dev_pesq": _fmt(set_pesq.get("gen_unseen3_dev", float("nan")), 4)}
            log.writerow(row)
            logf.flush()
            print(f"epoch {epoch + 1}/{epochs} step {step} loss {row['loss']} l_pesq {row['l_pesq']} "
                  f"tpesq_mos {row['tpesq_mos']} train64 {row['train64_pesq']} val_pesq {row['val_pesq']} "
                  f"(gap {row['gap']}) val_snr {row['val_snr']}"
                  + (f" gu_dev {row['gu_dev_pesq']} gm_dev {row['gm_dev_pesq']}"
                     + (f" gu2_dev {row['gu2_dev_pesq']}" if "gen_unseen2_dev" in extra else "")
                     + (f" gu3_dev {row['gu3_dev_pesq']}" if "gen_unseen3_dev" in extra else "")
                     + f" sel {row['sel_pesq']}" if extra else "")
                  + f" best {best:.4f} (ep {best_epoch}) "
                  f"[{epoch_s:.1f}s + val {val_s:.1f}s, {epoch_s / max(1, len(acc['loss'])):.3f}s/step]", flush=True)
            if early:
                print(f"early stop: no {'selection' if extra else 'val'} PESQ gain for {since_best} val points",
                      flush=True)
            if stop or early:
                break
        if swa_cfg is not None and swa_acc is not None and swa_acc["n"] == len(swa_cfg["epochs"]):
            # score the final SWA weights on the selection sets (same evaluation as best.pt)
            swa_model = copy.deepcopy(model)
            swa_model.load_state_dict(swa_state(swa_acc, model.state_dict()))
            res = {"validation": run_val(swa_model, val, device, vb, pool)[0]}
            for s, d in extra.items():
                res[s] = run_val(swa_model, d, device, vb, pool)[0]
            res = {"swa_epochs": swa_cfg["epochs"], "swa_n": swa_acc["n"], "select_sets": sel_sets,
                   **{SET_COLUMNS[s]: v for s, v in res.items()},
                   "sel_pesq": float(np.mean([res[s] for s in sel_sets])),
                   "best_sel_pesq": best, "best_epoch": best_epoch}
            (ckpt_dir / "swa_eval.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
            print("SWA weights: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items() if k.endswith("_pesq"))
                  + f" (best.pt selection {best:.4f} at epoch {best_epoch}); {swa_path}", flush=True)
    sel_name = "selection (" + " + ".join(sel_sets) + ")" if extra else "val"
    print(f"done: best {sel_name} PESQ {best:.4f} at epoch {best_epoch}; weights {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
