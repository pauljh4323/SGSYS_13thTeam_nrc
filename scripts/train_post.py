"""exp/r2-post: train the post-filter P1 (on z11a) or P2 (fusion of z11a, MP-SENet DNS, ZipEnhancer + post-filter).

Data: the cache of scripts/r2_post_data.py (--cache, chunk_CCC_mix.npz [+ chunk_CCC_zip.npz for P2]); z11a and the
pretrained models are frozen (their outputs are cached). Loss = -mean torch-pesq MOS (src/nrc/tpesq.py) of the
post-filter output against the clean (both in the noisy-RMS-normalised domain); optional train.lambda_mrstft x
multi-resolution STFT L1 (default 0; used only if PESQ-only training diverges, recorded in docs/exp_r2_post.md).
Selection (rule): every eval_every steps the model runs on dev/gen_unseen3_dev.npz (and dev/validation.npz for
reference) of the nrc_post package exactly as at inference (nrc.models.postfilt.enhance, 16-bit output), scored with
pesq 0.0.4 WB; best.pt = highest gen_unseen3_dev mean PESQ. No dev audio is used for training.
Resume: <ckpt-dir>/last.pt (model, optimizer, step, RNG, best) is written at every eval; --resume continues from it.
Fail loud: more than 20 consecutive non-finite losses raise.
exp/r2-p3 additions (docs/experiments/r2_p3.md): --npy-dir DIR unpacks every cache chunk once into DIR/<chunk>_<array>.npy
(resumable, atomic rename) and memory-maps them, so the 40000-mixture cache (~20 GB) is not held in RAM; model.stages /
model.stage_ch (P3b cascade); train.max_params (default 500 k = the r2-post rule); train.early_stop E = stop after E
consecutive evals without a new best G_unseen3_dev (0 = off); --n-chunks also limits the cache for P2-size ablations.
Run: python scripts/train_post.py --config configs/post/p1.yaml --cache DIR --dev DIR/dev --ckpt-dir DIR [--resume]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
L = 48000


def _pesq_item(args):
    from pesq import pesq
    ref, deg = args
    try:
        return float(pesq(16000, ref, deg, "wb"))
    except Exception:
        return float("nan")


class Rows:
    """Row-indexable view over per-chunk arrays (in RAM or memory-mapped); rows[idx] gathers in idx order."""

    def __init__(self, parts: list):
        self.parts = parts
        self.off = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.off[-1])

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        c = np.searchsorted(self.off, idx, side="right") - 1
        return np.stack([self.parts[ci][i - self.off[ci]] for ci, i in zip(c, idx)])


def _unpacked(npz: Path, key: str, npy_dir: Path):
    out = npy_dir / f"{npz.stem}_{key}.npy"
    if not out.is_file():
        tmp = out.with_name(out.name + ".tmp.npy")
        np.save(tmp, np.load(npz)[key])
        os.replace(tmp, out)
    return np.load(out, mmap_mode="r")


def load_cache(cache: Path, cands: list[str], n_chunks: int | None, npy_dir: Path | None = None):
    mix = sorted(cache.glob("chunk_*_mix.npz"))
    if n_chunks:
        mix = mix[:n_chunks]
        want = [f"chunk_{c:03d}_mix.npz" for c in range(n_chunks)]
        if [p.name for p in mix] != want:  # e.g. P2-ens must train on exactly P2's chunks 000..n-1
            raise FileNotFoundError(f"--n-chunks {n_chunks}: expected {want[0]}..{want[-1]} in {cache}")
    if not mix:
        raise FileNotFoundError(f"no chunk_*_mix.npz in {cache}")
    if npy_dir:
        npy_dir.mkdir(parents=True, exist_ok=True)
    D = {k: [] for k in ["noisy", "clean", *cands]}
    for p in mix:
        srcs = {k: p for k in ("noisy", "clean", *cands) if k != "zip"}
        if "zip" in cands:
            zp = p.with_name(p.name.replace("_mix", "_zip"))
            if not zp.is_file():
                raise FileNotFoundError(f"{zp} missing (run r2_post_data.py --stage zip)")
            srcs["zip"] = zp
        if npy_dir:
            for k, f in srcs.items():
                D[k].append(_unpacked(f, k, npy_dir))
        else:
            d = np.load(p)
            for k, f in srcs.items():
                D[k].append(np.load(f)[k] if f != p else d[k])
    for i, p in enumerate(mix):
        if len({v[i].shape for v in D.values()}) != 1:
            raise RuntimeError(f"{p.name}: arrays differ in shape {[v[i].shape for v in D.values()]}")
    return {k: Rows(v) for k, v in D.items()}


def batch_tensors(D, idx, cands, device):
    """Normalised noisy xn (B, L), candidates on (B, K, L) and clean (B, L), all / rms(noisy), float32 on device
    (the magnitude LS gain matching happens inside PostFilter.forward_norm)."""
    import torch
    x = torch.from_numpy(D["noisy"][idx].astype(np.float32) / 32768.0).to(device)
    r = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    xn = x / r
    cl = torch.from_numpy(D["clean"][idx].astype(np.float32)).to(device)
    on = torch.stack([torch.from_numpy(D[k][idx].astype(np.float32)).to(device) for k in cands], 1)
    return xn, on, cl


def mrstft_l1(y, c):
    import torch
    tot = 0.0
    for n_fft, hop in ((512, 128), (1024, 256), (256, 64)):
        w = torch.hann_window(n_fft, device=y.device)
        Y = torch.stft(y, n_fft, hop, window=w, return_complex=True).abs()
        C = torch.stft(c, n_fft, hop, window=w, return_complex=True).abs()
        tot = tot + (Y - C).abs().mean() + (torch.log(Y + 1e-5) - torch.log(C + 1e-5)).abs().mean()
    return tot / 3


def evaluate(model, dev: dict, cands, device, pool) -> tuple[float, np.ndarray]:
    from nrc.models.postfilt import enhance
    model.eval()
    ests = []
    for i in range(len(dev["noisy"])):
        x = dev["noisy"][i].astype(np.float64) / 32768.0
        y = enhance(model, x, [dev[k][i].astype(np.float64) / 32768.0 for k in cands], device)
        ests.append(np.clip(np.round(y * 32768), -32768, 32767) / 32768.0)
    model.train()
    refs = [c.astype(np.float64) / 32768.0 for c in dev["clean"]]
    p = np.array(list(pool.map(_pesq_item, zip(refs, ests), chunksize=8)))
    return float(np.nanmean(p)), p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dev", required=True, help="nrc_post/dev with gen_unseen3_dev.npz and validation.npz")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke: stop after N steps")
    ap.add_argument("--n-chunks", type=int, default=None, help="smoke: load only the first N chunks")
    ap.add_argument("--dev-subset", type=int, default=None, help="smoke: first N dev files")
    ap.add_argument("--pesq-jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--batch-size", type=int, default=None, help="smoke: override train.batch_size")
    ap.add_argument("--npy-dir", default=None, help="unpack chunks to DIR/*.npy once and memory-map them (exp/r2-p3)")
    ap.add_argument("--eval-every", type=int, default=None, help="smoke: override train.eval_every")
    ap.add_argument("--seed", type=int, default=None, help="override train.seed (exp/r2-p3 P2-ens members)")
    a = ap.parse_args(argv)

    import torch
    from nrc.models.postfilt import PostFilter, save
    from nrc.tpesq import pesq_loss

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    m, t = cfg["model"], cfg["train"]
    cands = list(m["cands"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    ck = Path(a.ckpt_dir)
    ck.mkdir(parents=True, exist_ok=True)
    seed = int(a.seed if a.seed is not None else t.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    t0 = time.time()
    D = load_cache(Path(a.cache), cands, a.n_chunks, Path(a.npy_dir) if a.npy_dir else None)
    N = len(D["noisy"])
    dev = {}
    for s in ("gen_unseen3_dev", "validation"):
        d = np.load(Path(a.dev) / f"{s}.npz")
        dev[s] = {k: d[k][:a.dev_subset] if a.dev_subset else d[k] for k in ("noisy", "clean", *cands)}
    print(f"cache {N} mixtures, cands {cands}, dev " + ", ".join(f"{s} {len(v['noisy'])}" for s, v in dev.items())
          + f", loaded in {time.time() - t0:.0f} s, device {device}", flush=True)

    model = PostFilter(k=len(cands), ch=int(m.get("ch", 48)), fuse_bias=float(m.get("fuse_bias", 3.0)),
                       stages=int(m.get("stages", 1)), stage_ch=m.get("stage_ch")).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    max_params = int(t.get("max_params", 500_000))
    if nparam >= max_params:
        raise SystemExit(f"{nparam} params >= {max_params} (rule)")
    patience = int(t.get("early_stop", 0))
    opt = torch.optim.Adam(model.parameters(), lr=float(t["lr"]))
    loss_fn = pesq_loss(1.0, 16000).to(device)
    lam = float(t.get("lambda_mrstft", 0.0))
    steps, bs, ev = int(t["steps"]), int(a.batch_size or t["batch_size"]), int(a.eval_every or t["eval_every"])
    lr_min = float(t.get("lr_min", t["lr"]))
    step, best, bad, since = 0, -1.0, 0, 0
    logp = ck / "train_log.csv"
    if a.resume and (ck / "last.pt").is_file():
        st = torch.load(ck / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, best, since = int(st["step"]), float(st["best"]), int(st.get("since", 0))
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed at step {step}, best gen_unseen3_dev {best:.4f}", flush=True)
    elif logp.is_file() and not a.resume:
        raise SystemExit(f"{logp} exists: pass --resume or use a fresh --ckpt-dir")
    print(f"seed {seed}, {len(D['noisy'])} mixtures in {len(D['noisy'].parts)} chunks, "
          f"params {nparam}, steps {steps}, batch {bs}, lr {t['lr']} -> {lr_min}, lambda_mrstft {lam}", flush=True)

    pool = ProcessPoolExecutor(a.pesq_jobs)
    if step == 0:  # fresh start (also --resume without last.pt: a crash before the first eval)
        base = {s: float(np.nanmean(np.array(list(pool.map(
            _pesq_item, zip([c.astype(np.float64) / 32768 for c in d["clean"]],
                            [z.astype(np.float64) / 32768 for z in d["z11a"]]), chunksize=8)))))
            for s, d in dev.items()}
        g3, _ = evaluate(model, dev["gen_unseen3_dev"], cands, device, pool)
        print(f"z11a cached: G3 dev {base['gen_unseen3_dev']:.4f}, validation {base['validation']:.4f}; "
              f"post-filter at init: G3 dev {g3:.4f}", flush=True)
        with open(logp, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "mos", "g3_dev", "val", "lr", "sec", "nonfinite"])
            csv.writer(f).writerow([0, "", "", f"{g3:.4f}", "", "", "", 0])
    model.train()
    run_l, run_m, nf, t1 = [], [], 0, time.time()
    if patience and since >= patience:
        print(f"early stop already reached ({since} evals without gain); best {best:.4f}", flush=True)
    while step < steps and (a.max_steps is None or step < a.max_steps) and not (patience and since >= patience):
        lr = lr_min + 0.5 * (float(t["lr"]) - lr_min) * (1 + np.cos(np.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.choice(N, bs, replace=False)
        xn, on, cl = batch_tensors(D, idx, cands, device)
        y, _, _, _ = model.forward_norm(xn, on)
        mos = loss_fn.mos(cl, y)
        loss = -mos.mean() + (lam * mrstft_l1(y, cl) if lam > 0 else 0.0)
        step += 1
        if not torch.isfinite(loss):
            bad += 1
            nf += 1
            opt.zero_grad(set_to_none=True)
            if bad > 20:
                raise RuntimeError(f"step {step}: {bad} consecutive non-finite losses")
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(t.get("grad_clip", 5.0)))
        opt.step()
        run_l.append(loss.item())
        run_m.append(mos.mean().item())
        if a.max_steps is not None:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
        if step % ev == 0 or step == steps:
            g3, _ = evaluate(model, dev["gen_unseen3_dev"], cands, device, pool)
            va, _ = evaluate(model, dev["validation"], cands, device, pool)
            row = [step, f"{np.mean(run_l):.4f}", f"{np.mean(run_m):.4f}", f"{g3:.4f}", f"{va:.4f}", f"{lr:.2e}",
                   f"{time.time() - t1:.0f}", nf]
            with open(logp, "a", newline="") as f:
                csv.writer(f).writerow(row)
            tag = ""
            if g3 > best:
                best, tag, since = g3, " *best", 0
                save(model, ck / "best.pt", {"step": step, "g3_dev": g3, "val": va, "config": a.config})
            else:
                since += 1
                tag = f" ({since}/{patience} without gain)" if patience else ""
            print(f"step {step}: loss {row[1]} mos {row[2]} | G3 dev {g3:.4f} val {va:.4f} | lr {lr:.1e} "
                  f"{row[6]} s, non-finite {nf}{tag}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "since": since,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, ck / "last.tmp")
            os.replace(ck / "last.tmp", ck / "last.pt")
            run_l, run_m, nf, t1 = [], [], 0, time.time()
    pool.shutdown()
    stopped = "early stop" if patience and since >= patience else "step budget" if step >= steps else "max-steps"
    print(f"done at step {step} ({stopped}); best gen_unseen3_dev {best:.4f} -> {ck / 'best.pt'}")
    (ck / "DONE").write_text(f"{step} {stopped} {best:.4f}\n") if stopped != "max-steps" else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
