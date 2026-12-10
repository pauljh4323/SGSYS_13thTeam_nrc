"""exp/r2-gap stage 1: GAP-URGENet Predictor zero-shot vs the P2 members and P2 (docs/experiments/r2_gap.md).

Every PESQ comes from scripts/eval.py --pred-dir; this script runs it and reads the per-file CSVs.
  score   eval.py --pred-dir outputs/ext_gap/<split> (configs/gen/ext_gap.yaml) on G_unseen3_dev and validation;
          z11a on validation from its cached 16-bit outputs if its per-file CSV is missing (configs/dl/gru_v8p2z11a.yaml)
  report  table: mean PESQ / SNR of GAP, z11a, MP-SENet DNS, ZipEnhancer, P2; per-file Pearson correlation of GAP's
          PESQ with each; oracle gain mean max(P2, GAP) - mean P2 (paired SE); stage-1 gate on G_unseen3_dev
          -> logs/r2_gap/stage1.txt
Run: python scripts/gen/r2_gap.py score; python scripts/gen/r2_gap.py report
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "r2_gap"
SPLITS = ("gen_unseen3_dev", "validation")
# member -> (config, outputs folder holding the per-file CSV, pred dir pattern)
SRC = {"GAP": ("configs/gen/ext_gap.yaml", "ext_gap", "outputs/ext_gap/{s}"),
       "z11a": ("configs/dl/gru_v8p2z11a.yaml", "gru_v8p2z11a", "outputs/gru_v8p2z11a/{s}/noisy"),
       "MP-SENet DNS": ("configs/gen/ext_mpsenet_dns.yaml", "ext_mpsenet_dns", "outputs/ext_mpsenet_dns/{s}"),
       "ZipEnhancer": ("configs/gen/ext_zipenhancer.yaml", "ext_zipenhancer", "outputs/ext_zipenhancer/{s}"),
       "P2": ("configs/post/r2post_p2.yaml", "r2post_p2", "outputs/r2post_p2/{s}")}
GATE_ORACLE = 0.03


def perfile(name: str, s: str) -> Path:
    return ROOT / "outputs" / SRC[name][1] / f"eval_{s}_pred.csv"


def score(a):
    LOG.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        for name in SRC:
            if perfile(name, s).is_file() and name != "GAP":
                continue
            if name not in ("GAP", "z11a"):
                raise FileNotFoundError(f"{perfile(name, s)} missing (cached per-file CSV of {name})")
            cfg, _, pat = SRC[name]
            pred = ROOT / pat.format(s=s)
            assert pred.is_dir(), f"{pred} missing (Colab outputs not copied back?)"
            cmd = [sys.executable, str(ROOT / "scripts" / "eval.py"), "--config", cfg, "--split", s,
                   "--pred-dir", str(pred.relative_to(ROOT)), "--jobs", str(a.jobs),
                   "--notes", f"exp/r2-gap stage 1 {name} zero-shot" if name == "GAP" else "exp/r2-gap stage 1 member"]
            log = LOG / f"eval_{name.split()[0]}_{s}.log"
            print("$", " ".join(cmd[1:]), ">", log.relative_to(ROOT), flush=True)
            with open(log, "w", encoding="utf-8") as f:
                subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def report(a):
    lines = ["exp/r2-gap stage 1: GAP-URGENet Predictor zero-shot (eval.py --pred-dir per-file CSVs, PESQ-WB pesq 0.0.4)"]
    gate = {}
    for s in SPLITS:
        df = {}
        for name in SRC:
            d = pd.read_csv(perfile(name, s)).set_index("segment_id")
            assert d["pesq"].notna().all(), f"{name} {s}: missing PESQ"
            df[name] = d
        ids = df["P2"].index
        for name, d in df.items():
            assert set(d.index) == set(ids), f"{name} {s}: file sets differ"
        P = pd.DataFrame({n: d.loc[ids, "pesq"] for n, d in df.items()})
        S = pd.DataFrame({n: d.loc[ids, "snr_db"] for n, d in df.items()})
        n = len(P)
        lines += ["", f"## {s} (n = {n})", "| system | PESQ | SNR dB | corr(PESQ_GAP, PESQ_system) | GAP - system (z) |",
                  "|---|---|---|---|---|"]
        for name in SRC:
            d = P["GAP"] - P[name]
            z = d.mean() / (d.std(ddof=1) / np.sqrt(n)) if name != "GAP" else np.nan
            c = np.corrcoef(P["GAP"], P[name])[0, 1] if name != "GAP" else 1.0
            lines.append(f"| {name} | {P[name].mean():.4f} | {S[name].mean():+.2f} | {c:.3f} | "
                         + ("" if name == "GAP" else f"{d.mean():+.4f} ({z:+.1f})") + " |")
        o = np.maximum(P["P2"], P["GAP"]) - P["P2"]
        lines.append(f"oracle gain mean max(P2, GAP) - P2 = {o.mean():+.4f} ± {o.std(ddof=1) / np.sqrt(n):.4f}; "
                     f"GAP > P2 on {(P['GAP'] > P['P2']).sum()} / {n} files")
        o3 = np.maximum.reduce([P["z11a"], P["MP-SENet DNS"], P["ZipEnhancer"], P["GAP"]]) - \
            np.maximum.reduce([P["z11a"], P["MP-SENet DNS"], P["ZipEnhancer"]])
        lines.append(f"(reference) oracle over members: best of 4 incl. GAP - best of 3 = {o3.mean():+.4f}")
        # per SNR
        snr = df["P2"].loc[ids, "target_snr_db"]
        lines.append("per target SNR: " + "; ".join(
            f"{k:+g} dB GAP {P['GAP'][snr == k].mean():.3f} / P2 {P['P2'][snr == k].mean():.3f} / "
            f"oracle {o[snr == k].mean():+.3f}" for k in sorted(snr.unique())))
        if s == "gen_unseen3_dev":
            best_ext = max(P["MP-SENet DNS"].mean(), P["ZipEnhancer"].mean())
            gate = {"raw": P["GAP"].mean() >= best_ext, "oracle": o.mean() >= GATE_ORACLE,
                    "vals": (P["GAP"].mean(), best_ext, o.mean())}
    g, ok = gate["vals"], gate["raw"] and gate["oracle"]
    lines += ["", "## Stage-1 gate (G_unseen3_dev)",
              f"- GAP raw {g[0]:.4f} >= max(MP-SENet DNS, ZipEnhancer) {g[1]:.4f}: {'PASS' if gate['raw'] else 'FAIL'}",
              f"- oracle gain vs P2 {g[2]:+.4f} >= +{GATE_ORACLE}: {'PASS' if gate['oracle'] else 'FAIL'}",
              f"**STAGE 1: {'PASS -> stage 2' if ok else 'FAIL -> stop'}**"]
    txt = "\n".join(lines)
    print(txt)
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / "stage1.txt").write_text(txt + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["score", "report"])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    {"score": score, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
