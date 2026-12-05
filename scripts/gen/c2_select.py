"""exp/r2-c2: numpy GBM predictor (JSON trees from c2_fit.py, no sklearn/pickle) + per-file hard selection.

Rule: docs/exp_r2_c2.md. Selection: k* = argmax_k pred_k; output y_k* if pred_k* > tau, else z11a.
  dev   python scripts/gen/c2_select.py dev  > logs/r2_c2/select_dev.txt
        numpy vs sklearn cross-check; tau x feature set picked by the highest pooled mean gain over the 4 gen dev sets
        (1148 files); per-set gain (paired, z), selection rates; PASS = G_unseen3_dev >= +0.010 and > 0 on the other three.
  write python scripts/gen/c2_select.py write --featset F --tau T --split S [...]
        copies the selected 16-bit output per file to outputs/c2_sel/<split>/<noisy name> (for eval.py --pred-dir with
        configs/combo/c2_sel.yaml) and writes outputs/c2_sel/choice_<split>.csv. Needs outputs/c2/feat_<split>.csv.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts" / "gen"), str(REPO / "src")]
from c2_features import CFG, K  # noqa: E402

TAUS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
DEV = ("gen_unseen3_dev", "gen_unseen_dev", "gen_unseen2_dev", "gen_multi_dev")
FEATSETS = ("full", "diff")


class GBM:
    """Numpy evaluation of exported HistGradientBoostingRegressor trees."""

    def __init__(self, path: Path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.featset = d["featset"]
        self.models = {}
        for k, m in d["models"].items():
            trees = [{a: np.asarray(t[a]) for a in ("f", "t", "l", "r", "leaf", "v", "miss_left")} for t in m["trees"]]
            self.models[k] = (m["features"], m["baseline"], trees)

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(F), len(K)))
        for j, k in enumerate(K):
            cols, base, trees = self.models[k]
            X = F[cols].values
            acc = np.full(len(X), base)
            rows = np.arange(len(X))
            for t in trees:
                node = np.zeros(len(X), dtype=np.int64)
                for _ in range(64):
                    leaf = t["leaf"][node] == 1
                    if leaf.all():
                        break
                    x = X[rows, t["f"][node]]
                    go_left = np.where(np.isnan(x), t["miss_left"][node] == 1, x <= t["t"][node])
                    nxt = np.where(go_left, t["l"][node], t["r"][node])
                    node = np.where(leaf, node, nxt)
                acc += t["v"][node]
            out[:, j] = acc
        return out


def pesq_table(split: str) -> pd.DataFrame:
    return pd.DataFrame({m: pd.read_csv(REPO / "outputs" / c / f"eval_{split}_outputs.csv").set_index("segment_id").pesq
                         for m, c in CFG.items()})


def choose(pred: np.ndarray, tau: float) -> np.ndarray:
    return np.where(pred.max(1) > tau, pred.argmax(1) + 1, 0)


def paired(P: pd.DataFrame, ch: np.ndarray):
    d = P.values[np.arange(len(P)), ch] - P.z11a.values
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), se, (d.mean() / se if se > 0 else np.nan)


def cmd_dev(a) -> None:
    data = {}
    for fs in FEATSETS:
        g = GBM(REPO / "outputs" / "c2" / f"gbm_{fs}.json")
        for s in DEV:
            F = pd.read_csv(REPO / "outputs" / "c2" / f"feat_{s}.csv").set_index("segment_id")
            pr = g.predict(F)
            sk = np.column_stack([pd.read_csv(REPO / "outputs" / "c2" / f"pred_sk_{fs}_{k}_{s}.csv").set_index("segment_id")
                                  .loc[F.index].pred.values for k in K])
            err = np.abs(pr - sk).max()
            assert err < 1e-9, (fs, s, err)
            P = pesq_table(s).loc[F.index]
            truth = (P[list(K)].values - P[["z11a"]].values)
            data[fs, s] = (pr, P)
            print(f"[{fs}] {s}: numpy == sklearn (max |diff| {err:.1e}); corr(pred, true) "
                  + ", ".join(f"{k} {np.corrcoef(pr[:, j], truth[:, j])[0, 1]:.3f}" for j, k in enumerate(K))
                  + f"; oracle all four {P.max(1).mean() - P.z11a.mean():+.4f}")
    print("\npooled 4-set mean gain vs z11a (1148 files) per feature set x tau; per set G3 / GU / GU2 / GM:")
    best = None
    for fs in FEATSETS:
        for tau in TAUS:
            per = {s: paired(data[fs, s][1], choose(data[fs, s][0], tau)) for s in DEV}
            n = {s: len(data[fs, s][1]) for s in DEV}
            pooled = sum(per[s][0] * n[s] for s in DEV) / sum(n.values())
            print(f"  {fs:4s} tau {tau:<5}: pooled {pooled:+.4f} | " + " / ".join(f"{per[s][0]:+.4f} (z {per[s][2]:+.1f})" for s in DEV))
            if best is None or pooled > best[0]:
                best = (pooled, fs, tau, per)
    pooled, fs, tau, per = best
    print(f"\nPICK (highest pooled gen-dev gain): featset {fs}, tau {tau}; pooled {pooled:+.4f}")
    for s in DEV:
        pr, P = data[fs, s]
        ch = choose(pr, tau)
        rates = np.bincount(ch, minlength=4) / len(ch)
        print(f"  {s:16s} gain {per[s][0]:+.4f} ± {per[s][1]:.4f} (z {per[s][2]:+.1f}); selected z11a/{'/'.join(K)} "
              + "/".join(f"{r:.2f}" for r in rates))
    ok = per["gen_unseen3_dev"][0] >= 0.010 and all(per[s][0] > 0 for s in DEV[1:])
    print("STAGE PASS (G_unseen3_dev >= +0.010 and > 0 on the other three):", "PASS -> gate" if ok else "FAIL")


def cmd_write(a) -> None:
    from nrc.io import load_manifest, resolve_data_root
    g = GBM(REPO / "outputs" / "c2" / f"gbm_{a.featset}.json")
    root = resolve_data_root(None)
    for s in a.split:
        man = load_manifest(root, s).set_index("segment_id")
        F = pd.read_csv(REPO / "outputs" / "c2" / f"feat_{s}.csv").set_index("segment_id").loc[man.index]
        pr = g.predict(F); ch = choose(pr, a.tau)
        names = ("z11a",) + K
        dst = REPO / "outputs" / "c2_sel" / s
        dst.mkdir(parents=True, exist_ok=True)
        for sid, c in zip(man.index, ch):
            rel = man.loc[sid, "noisy_path"]
            shutil.copyfile(REPO / "outputs" / CFG[names[c]] / s / rel, dst / Path(rel).name)
        pd.DataFrame({"segment_id": man.index, "choice": [names[c] for c in ch],
                      **{f"pred_{k}": pr[:, j] for j, k in enumerate(K)}}).to_csv(
            REPO / "outputs" / "c2_sel" / f"choice_{s}.csv", index=False)
        print(f"{s}: {len(man)} files; selected " + ", ".join(f"{n} {np.mean(ch == i):.3f}" for i, n in enumerate(names)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("dev")
    w = sp.add_parser("write")
    w.add_argument("--featset", required=True, choices=FEATSETS)
    w.add_argument("--tau", type=float, required=True)
    w.add_argument("--split", action="append", required=True)
    a = ap.parse_args(argv)
    {"dev": cmd_dev, "write": cmd_write}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
