"""exp/r2-c2 stage 2: small CNN predictor of PESQ_k - PESQ_z11a (design fixed in docs/exp_r2_c2.md before any result).

  cache  python scripts/gen/c2_cnn.py cache --split c2_train --split gen_unseen3_dev ...   -> outputs/c2/mel_<split>.npz
         (float16 [n, 4, 40, 189]: log-mel x, then log-mel(y'_k) - log-mel(y'_z11a) for k = z12a, z12b, z12b_swa)
  cv     python scripts/gen/c2_cnn.py cv [--fold F]   (one fold per call, resumable) 5-fold GroupKFold by noise recording on c2_train: corr + CV selection gain
  fit    python scripts/gen/c2_cnn.py fit    final fit on all of c2_train -> outputs/c2/cnn.pt (state_dict)
  dev    python scripts/gen/c2_cnn.py dev    predictions on the 4 gen dev sets, tau pick (pooled), PASS check
  write  python scripts/gen/c2_cnn.py write --tau T --split S ...   selected outputs -> outputs/c2_sel_cnn/<split>/
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import stft

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "gen"), str(REPO / "src")]
from c2_features import CFG, K, ls  # noqa: E402
from c2_select import DEV, TAUS, choose, paired, pesq_table  # noqa: E402

SR, NFFT, HOP, NMEL, NFR = 16000, 512, 256, 40, 189  # 3 s -> 189 frames (padded STFT)
EPOCHS, BATCH, LR, WD, SEED = 20, 64, 1e-3, 1e-4, 0
torch.set_num_threads(4)


def mel_fb() -> np.ndarray:
    hz2m = lambda f: 2595 * np.log10(1 + f / 700)
    m2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = m2hz(np.linspace(0, hz2m(SR / 2), NMEL + 2))
    f = np.arange(NFFT // 2 + 1) * SR / NFFT
    fb = np.zeros((NMEL, f.size))
    for i in range(NMEL):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return fb


FB = mel_fb()


def logmel(x: np.ndarray) -> np.ndarray:
    P = np.abs(stft(x, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)[2]) ** 2
    return np.log10(FB @ P + 1e-10)


def read(p):
    x, sr = sf.read(str(p), dtype="float64")
    assert sr == SR and x.ndim == 1, p
    return x


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        ch, layers = [2, 16, 32, 64, 64], []
        for i in range(4):
            layers += [nn.Conv2d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]), nn.ReLU()]
            if i < 3:
                layers.append(nn.MaxPool2d(2))
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(128 + 3, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, k):
        h = self.conv(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3)), nn.functional.one_hot(k, 3).float()], 1)
        return self.head(h).squeeze(1)


def load_mel(split):
    d = np.load(REPO / "outputs" / "c2" / f"mel_{split}.npz", allow_pickle=False)
    return d["ids"], d["mel"]


def norm_stats(mel, idx=None):
    """Per-group mean/std (x = channel 0; d = channels 1-3 pooled), accumulated in float64 chunks (low memory)."""
    idx = np.arange(len(mel)) if idx is None else idx
    s = np.zeros(2); s2 = np.zeros(2); n = np.zeros(2)
    for b in range(0, len(idx), 256):
        m = mel[idx[b:b + 256]].astype(np.float64)
        for g, sl in ((0, slice(0, 1)), (1, slice(1, 4))):
            v = m[:, sl]; s[g] += v.sum(); s2[g] += (v ** 2).sum(); n[g] += v.size
    mu = s / n
    return mu.astype(np.float32), (np.sqrt(s2 / n - mu ** 2) + 1e-6).astype(np.float32)


def pairs(mel, files, ks, mu, sd):
    """(file, k) -> 2-channel input [x, d_k], normalised per channel group (x: ch 0 stats; d: pooled diff stats)."""
    x = (mel[files, 0].astype(np.float32) - mu[0]) / sd[0]
    d = (mel[files, 1 + ks].astype(np.float32) - mu[1]) / sd[1]
    return np.stack([x, d], 1)


def train(mel, Y, idx, mu, sd, seed=SEED):
    """Batches are built on the fly from the float16 cache (no full float32 copy of the training set)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    files = np.tile(idx, 3); ks = np.repeat(np.arange(3), len(idx))
    T = (Y[files, ks] * 10.0).astype(np.float32)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.HuberLoss(delta=1.0)
    for ep in range(EPOCHS):
        net.train(); perm = rng.permutation(len(T)); tot = 0.0
        for b in range(0, len(T), BATCH):
            i = perm[b:b + BATCH]
            xb = torch.from_numpy(pairs(mel, files[i], ks[i], mu, sd))
            opt.zero_grad(); loss = lossf(net(xb, torch.from_numpy(ks[i])), torch.from_numpy(T[i]))
            loss.backward(); opt.step(); tot += loss.item() * len(i)
        print(f"    epoch {ep + 1:2d} loss {tot / len(T):.4f}", flush=True)
    return net


@torch.no_grad()
def predict(net, mel, mu, sd) -> np.ndarray:
    net.eval(); out = np.zeros((len(mel), 3))
    for b in range(0, len(mel), 256):
        idx = np.arange(b, min(b + 256, len(mel)))
        for j in range(3):
            ks = np.full(len(idx), j)
            out[idx, j] = net(torch.from_numpy(pairs(mel, idx, ks, mu, sd)), torch.from_numpy(ks)).numpy() / 10.0
    return out


def targets(ids):
    P = pesq_table("c2_train").loc[ids]
    return P, np.column_stack([(P[k] - P.z11a).values for k in K])


def cmd_cache(a):
    from nrc.io import load_manifest, resolve_data_root, split_root
    root = resolve_data_root(None)
    for s in a.split:
        man = load_manifest(root, s); sr_ = split_root(root, s)
        mel = np.zeros((len(man), 4, NMEL, NFR), np.float16)
        for i, (_, r) in enumerate(man.iterrows()):
            x = read(sr_ / r.noisy_path)
            ys = {m: ls(read(REPO / "outputs" / c / s / r.noisy_path), x) for m, c in CFG.items()}
            L0 = logmel(ys["z11a"]); mel[i, 0] = logmel(x)
            for j, k in enumerate(K):
                mel[i, 1 + j] = logmel(ys[k]) - L0
        np.savez(REPO / "outputs" / "c2" / f"mel_{s}.npz", ids=np.array(man.segment_id.tolist(), dtype="U64"), mel=mel)
        print(f"{s}: {mel.shape}")


def gkf(groups, n=5):
    """Deterministic GroupKFold equivalent (sklearn's algorithm: groups sorted by size, greedily to the lightest fold)."""
    u, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt, kind="stable"); load = np.zeros(n); fold_of = np.zeros(len(u), int)
    for g in order:
        f = int(np.argmin(load)); fold_of[g] = f; load[f] += cnt[g]
    return [np.flatnonzero(fold_of[inv] == f) for f in range(n)]


def run_cv(a):
    ids, mel = load_mel("c2_train")
    man = pd.read_csv(REPO / "data" / "gen" / "c2_train" / "samples.csv").set_index("segment_id")
    P, Y = targets(ids)
    folds = gkf(man.loc[ids, "noise_file"].values)
    todo = range(5) if a.fold is None else [a.fold - 1]
    for f in todo:  # one fold per call is resumable: predictions saved per fold
        te = folds[f]
        tr = np.setdiff1d(np.arange(len(ids)), te)
        mu, sd = norm_stats(mel, tr)
        print(f"  fold {f + 1}: train {len(tr)}, test {len(te)}", flush=True)
        net = train(mel, Y, tr, mu, sd)
        np.save(REPO / "outputs" / "c2" / f"cnn_cv_fold{f + 1}.npy", predict(net, mel[te], mu, sd))
    if a.fold is not None and not all((REPO / "outputs" / "c2" / f"cnn_cv_fold{f + 1}.npy").exists() for f in range(5)):
        return
    cv = np.zeros_like(Y)
    for f, te in enumerate(folds):
        cv[te] = np.load(REPO / "outputs" / "c2" / f"cnn_cv_fold{f + 1}.npy", allow_pickle=False)
    corr = [np.corrcoef(cv[:, j], Y[:, j])[0, 1] for j in range(3)]
    print("CV corr(pred, true delta): " + ", ".join(f"{k} {c:.3f}" for k, c in zip(K, corr)))
    print("EARLY STOP (all three < 0.30 -> close C2):", "STOP" if max(corr) < 0.30 else "continue")
    for tau in TAUS:
        ch = choose(cv, tau); g = paired(P[["z11a", *K]], ch)
        print(f"  CV selection tau {tau:<5}: gain {g[0]:+.4f}; rates z11a/{'/'.join(K)} "
              + "/".join(f"{r:.2f}" for r in np.bincount(ch, minlength=4) / len(ch)))


def run_fit(a):
    ids, mel = load_mel("c2_train")
    _, Y = targets(ids)
    mu, sd = norm_stats(mel)
    net = train(mel, Y, np.arange(len(ids)), mu, sd)
    torch.save({"state": net.state_dict(), "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd)},
               REPO / "outputs" / "c2" / "cnn.pt")
    print(f"saved outputs/c2/cnn.pt; params {sum(p.numel() for p in net.parameters())}")


def load_net():
    d = torch.load(REPO / "outputs" / "c2" / "cnn.pt", weights_only=True)
    net = Net(); net.load_state_dict(d["state"])
    return net, d["mu"].numpy(), d["sd"].numpy()


def run_dev(a):
    net, mu, sd = load_net()
    data = {}
    for s in DEV:
        ids, mel = load_mel(s)
        pr = predict(net, mel, mu, sd); P = pesq_table(s).loc[ids]
        truth = P[list(K)].values - P[["z11a"]].values
        data[s] = (pr, P)
        print(f"{s}: corr(pred, true) " + ", ".join(f"{k} {np.corrcoef(pr[:, j], truth[:, j])[0, 1]:.3f}" for j, k in enumerate(K)))
    best = None
    for tau in TAUS:
        per = {s: paired(data[s][1], choose(data[s][0], tau)) for s in DEV}
        n = {s: len(data[s][1]) for s in DEV}
        pooled = sum(per[s][0] * n[s] for s in DEV) / sum(n.values())
        print(f"  tau {tau:<5}: pooled {pooled:+.4f} | " + " / ".join(f"{per[s][0]:+.4f} (z {per[s][2]:+.1f})" for s in DEV))
        if best is None or pooled > best[0]:
            best = (pooled, tau, per)
    pooled, tau, per = best
    print(f"\nPICK tau {tau}; pooled {pooled:+.4f}")
    for s in DEV:
        ch = choose(data[s][0], tau)
        print(f"  {s:16s} gain {per[s][0]:+.4f} ± {per[s][1]:.4f} (z {per[s][2]:+.1f}); selected z11a/{'/'.join(K)} "
              + "/".join(f"{r:.2f}" for r in np.bincount(ch, minlength=4) / len(ch)))
    ok = per["gen_unseen3_dev"][0] >= 0.010 and all(per[s][0] > 0 for s in DEV[1:])
    print("STAGE PASS (G_unseen3_dev >= +0.010 and > 0 on the other three):", "PASS -> gate" if ok else "FAIL")


def run_write(a):
    from nrc.io import load_manifest, resolve_data_root
    net, mu, sd = load_net(); root = resolve_data_root(None); names = ("z11a",) + K
    for s in a.split:
        man = load_manifest(root, s).set_index("segment_id")
        ids, mel = load_mel(s); ch = choose(predict(net, mel, mu, sd), a.tau)
        dst = REPO / "outputs" / "c2_sel_cnn" / s; dst.mkdir(parents=True, exist_ok=True)
        for sid, c in zip(ids, ch):
            rel = man.loc[sid, "noisy_path"]
            shutil.copyfile(REPO / "outputs" / CFG[names[c]] / s / rel, dst / Path(rel).name)
        pd.DataFrame({"segment_id": ids, "choice": [names[c] for c in ch]}).to_csv(
            REPO / "outputs" / "c2_sel_cnn" / f"choice_{s}.csv", index=False)
        print(f"{s}: selected " + ", ".join(f"{n} {np.mean(ch == i):.3f}" for i, n in enumerate(names)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cache"); c.add_argument("--split", action="append", required=True)
    cvp = sp.add_parser("cv"); cvp.add_argument("--fold", type=int, choices=range(1, 6), default=None)
    for n in ("fit", "dev"):
        sp.add_parser(n)
    w = sp.add_parser("write"); w.add_argument("--tau", type=float, required=True); w.add_argument("--split", action="append", required=True)
    a = ap.parse_args(argv)
    {"cache": cmd_cache, "cv": run_cv, "fit": run_fit, "dev": run_dev, "write": run_write}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
