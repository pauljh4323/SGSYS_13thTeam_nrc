"""exp/r2-c2 stage 1: fit the per-model PESQ-delta regressors on c2_train only (env ext_cvs: sklearn 1.7.2; dev tool, never main.py).

Rule: docs/exp_r2_c2.md. Inputs: outputs/c2/feat_<split>.csv (scripts/gen/c2_features.py, env nrc) and eval.py per-file CSVs
outputs/<cfg>/eval_c2_train_outputs.csv. target_k = PESQ_k - PESQ_z11a, k in (z12a, z12b, z12b_swa).
- 5-fold GroupKFold on c2_train grouped by the primary noise recording (manifest noise_file): CV predictions -> correlation of
  predicted vs true delta per k, and the CV selection gain on c2_train per tau (diagnostic only; tau is picked on gen dev).
- Final fit on all of c2_train, exported to JSON (no pickle): outputs/c2/gbm_<featset>.json
  {featset, features per k, baseline per k, trees per k: [{f, t, l, r, leaf, v} arrays]}. Rule per node: x[f] <= t -> left.
- sklearn predictions for the gen dev (and, for the gate, test) feature files: outputs/c2/pred_sk_<featset>_<split>.csv
  (cross-check for the numpy predictor in c2_select.py).
- Feature importance: total split gain per feature summed over the 3 final models (full set).
Run (repo root): D:/miniconda3/envs/ext_cvs/python.exe scripts/gen/c2_fit.py [--pred-splits ...] > logs/r2_c2/fit.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "gen"))
from c2_features import CFG, K, featset  # noqa: E402

PARAMS = dict(random_state=0, max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
TAUS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
DEV = ("gen_unseen3_dev", "gen_unseen_dev", "gen_unseen2_dev", "gen_multi_dev")


def pesq_table(split: str) -> pd.DataFrame:
    t = {m: pd.read_csv(REPO / "outputs" / c / f"eval_{split}_outputs.csv").set_index("segment_id").pesq for m, c in CFG.items()}
    return pd.DataFrame(t)


def export(model, cols) -> dict:
    trees = []
    for (p,) in model._predictors:
        n = p.nodes
        assert not n["is_categorical"].any()
        trees.append({"f": n["feature_idx"].tolist(), "t": n["num_threshold"].tolist(), "l": n["left"].tolist(),
                      "r": n["right"].tolist(), "leaf": n["is_leaf"].astype(int).tolist(), "v": n["value"].tolist(),
                      "miss_left": n["missing_go_to_left"].astype(int).tolist()})
    return {"features": list(cols), "baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def select_gain(P: pd.DataFrame, pred: np.ndarray, tau: float):
    """P: PESQ per model (cols z11a + K); pred: (n, 3) predicted deltas. -> mean gain vs z11a, choice per file."""
    best = pred.argmax(1); bv = pred.max(1)
    choice = np.where(bv > tau, best + 1, 0)
    got = P.values[np.arange(len(P)), choice]
    return float(np.mean(got - P.z11a.values)), choice


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-splits", nargs="*", default=list(DEV))
    a = ap.parse_args(argv)
    F = pd.read_csv(REPO / "outputs" / "c2" / "feat_c2_train.csv").set_index("segment_id")
    man = pd.read_csv(REPO / "data" / "gen" / "c2_train" / "samples.csv").set_index("segment_id")
    P = pesq_table("c2_train").loc[F.index]
    assert P.notna().all().all(), "PESQ failures in c2_train"
    groups = man.loc[F.index, "noise_file"].values
    Y = {k: (P[k] - P.z11a).values for k in K}
    print(f"c2_train n {len(F)}, groups (noise recordings) {len(set(groups))}; mean PESQ "
          + ", ".join(f"{m} {P[m].mean():.4f}" for m in P))
    print("oracle (max over models - z11a): " + ", ".join(
        f"z11a+{k} {np.maximum(P[k], P.z11a).mean() - P.z11a.mean():+.4f}" for k in K)
          + f", all four {P.max(1).mean() - P.z11a.mean():+.4f}")
    gkf = GroupKFold(n_splits=5)
    for fs in ("full", "diff"):
        cv = np.zeros((len(F), len(K)))
        out = {"featset": fs, "params": PARAMS, "models": {}}
        for j, k in enumerate(K):
            cols = featset(F.columns, fs, k)
            X = F[cols].values
            for tr, te in gkf.split(X, Y[k], groups):
                cv[te, j] = HistGradientBoostingRegressor(**PARAMS).fit(X[tr], Y[k][tr]).predict(X[te])
            m = HistGradientBoostingRegressor(**PARAMS).fit(X, Y[k])
            out["models"][k] = export(m, cols)
            if fs == "full":
                gain = pd.Series(0.0, index=cols)
                for (p,) in m._predictors:
                    n = p.nodes[~p.nodes["is_leaf"].astype(bool)]
                    np.add.at(gain.values, n["feature_idx"], n["gain"])
                imp = gain if j == 0 else imp.add(gain, fill_value=0.0)
            for s in a.pred_splits:
                Fd = pd.read_csv(REPO / "outputs" / "c2" / f"feat_{s}.csv").set_index("segment_id")
                pd.DataFrame({"segment_id": Fd.index, "pred": m.predict(Fd[cols].values)}).to_csv(
                    REPO / "outputs" / "c2" / f"pred_sk_{fs}_{k}_{s}.csv", index=False)
        (REPO / "outputs" / "c2" / f"gbm_{fs}.json").write_text(json.dumps(out), encoding="utf-8")
        print(f"\n[{fs}] CV (5-fold GroupKFold by noise recording): corr(pred, true delta) "
              + ", ".join(f"{k} {np.corrcoef(cv[:, j], Y[k])[0, 1]:.3f}" for j, k in enumerate(K)))
        for tau in TAUS:
            g, ch = select_gain(P[["z11a", *K]], cv, tau)
            rates = np.bincount(ch, minlength=4) / len(ch)
            print(f"  CV selection tau {tau:<5}: gain {g:+.4f}; rates z11a/{'/'.join(K)} "
                  + "/".join(f"{r:.2f}" for r in rates))
        if fs == "full":
            imp = imp / imp.sum()
            print("  top features by split gain (full, 3 models): "
                  + ", ".join(f"{c} {v:.3f}" for c, v in imp.sort_values(ascending=False).head(10).items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
