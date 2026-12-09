"""exp/r2-shape: fixed PESQ shaping (nrc.shape) on top of P2 - apply, screen, sanity, gate (docs/experiments/r2_shape.md).

Every number comes from scripts/eval.py --pred-dir; this script only writes 16-bit wavs and reads eval.py's per-file CSVs.
Sources of the input waveforms (never re-running the pretrained models):
  p2       cached P2 outputs outputs/r2post_p2/<set>/ (16-bit; main.py path up to 1 LSB, docs/exp_r2_post.md)
  prepost  P2's fusion output BEFORE the learned post-filter gain (gain := 1): z11a in-process (float, as main.py),
           cached MP-SENet DNS / ZipEnhancer 16-bit outputs, post_p2 fusion weights; written once to r2shapepre_none
  clean    the clean reference (sanity: PESQ(clean, shape(clean)))
Output: outputs/<stem>/<set>/<noisy filename> (main.py's 16-bit writer), config configs/shape/<stem>.yaml
(stem = r2shape_<id> | r2shapepre_<id> | r2shapeclean_<id>, id = nrc.shape.config_name or "none").

Run from the repo root (env nrc), long stages in their own window; every stage is resumable (skips existing CSVs):
  python scripts/gen/r2_shape.py screen          # coordinate search on gen_unseen3_dev  -> logs/r2_shape/screen.csv
  python scripts/gen/r2_shape.py sanity          # PESQ(clean, shape(clean)) on validation
  python scripts/gen/r2_shape.py gate <id>       # the ONE selected config on the gate sets (gen_test used once)
  python scripts/gen/r2_shape.py report <id>     # paired tables vs P2                      -> logs/r2_shape/gate.txt
  python scripts/gen/r2_shape.py diag [<id>]     # same filter on cached MP-SENet / ZipEnhancer outputs (not selection)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nrc import shape as S  # noqa: E402
from nrc.io import load_manifest, resolve_data_root, split_root, write_wav_pcm16  # noqa: E402

P2 = "r2post_p2"
DEV = "gen_unseen3_dev"
TEST = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test", "gen_low"]
SECONDARY = {"validation": -0.03, "val_remix": -0.02}
PROBE = (-30, -20, -10, 0)
LOG = ROOT / "logs" / "r2_shape"
P2_CFG = yaml.safe_load((ROOT / "configs" / "submission.yaml").read_text(encoding="utf-8"))

GRID = {"hp": [300.0, 400.0, 500.0], "floor_db": [-15.0, -20.0, -25.0, -30.0], "cut": [625.0, 750.0, 1000.0, 1500.0],
        "depth": [10.0, 15.0, 20.0, 25.0, 30.0], "eq_db": [None, S.TEAM4_TUNED.eq_db]}
MAX_CONFIGS = 60
EXT = {"mpsenet": "ext_mpsenet_dns", "zip": "ext_zipenhancer"}  # diag: cached pretrained outputs (not P2)


def stem(src: str, cfg: S.ShapeConfig | None) -> str:
    return {"p2": "r2shape_", "prepost": "r2shapepre_", "clean": "r2shapeclean_",
            "mpsenet": "r2shapemp_", "zip": "r2shapezip_"}[src] + (
        "none" if cfg is None else S.config_name(cfg))


def manifest(split: str) -> tuple[pd.DataFrame, Path]:
    root = resolve_data_root(None)
    return load_manifest(root, split), split_root(root, split)


def set_dir(split_tag: str) -> str:
    """validation_gain-10dB -> validation (manifest split of a probe dir)."""
    return split_tag.split("_gain")[0]


def write_config(st: str, src: str, cfg: S.ShapeConfig | None) -> Path:
    p = ROOT / "configs" / "shape" / f"{st}.yaml"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        method, params = ("noisy", {}) if src == "clean" else (P2_CFG["method"], P2_CFG["params"])
        body = {"method": method, "params": params, "shape_source": src,
                "shape": None if cfg is None else cfg.as_dict()}
        head = (f"# exp/r2-shape ({src}): scored with eval.py --pred-dir outputs/{st}/<set>; wavs by "
                "scripts/gen/r2_shape.py\n")
        p.write_text(head + yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return p


# ---------------------------------------------------------------- prepost (fusion before the post-filter gain)
_PRE: dict = {}


def prepost_wave(x: np.ndarray, z: np.ndarray, m: np.ndarray, q: np.ndarray) -> np.ndarray:
    import torch
    from nrc.methods import p2_fusion
    from nrc.models import postfilt
    if "model" not in _PRE:
        torch.set_num_threads(4)
        _PRE["model"] = p2_fusion._post(P2_CFG["params"]["post_weights"])
    model = _PRE["model"]
    xn, on, r = postfilt.prepare(x, [z, m, q])
    # forward_norm with the gain head forced to 1: 2 * sigmoid(g) := 1  <=> sigmoid := 0.5 (only used for the gain)
    sig = torch.sigmoid
    torch.sigmoid = lambda t: torch.full_like(t, 0.5)
    try:
        with torch.inference_mode():
            y, gain, _, a = model.forward_norm(torch.from_numpy(xn.astype(np.float32))[None],
                                               torch.from_numpy(on.astype(np.float32))[None])
    finally:
        torch.sigmoid = sig
    assert float(gain.min()) == 1.0 == float(gain.max())
    y = np.nan_to_num(y[0].double().numpy() * (r / float(a[0, 0])))
    pk = float(np.max(np.abs(y)))
    return y * (postfilt.OUT_PEAK / pk) if pk > postfilt.OUT_PEAK else y


def build_prepost(split: str) -> Path:
    from nrc.methods import gru_mask
    out = ROOT / "outputs" / stem("prepost", None) / split
    m, root = manifest(split)
    if out.is_dir() and len(list(out.glob("*.wav"))) == len(m):
        return out
    pz = P2_CFG["params"]
    for i, rel in enumerate(m.noisy_path):
        name = Path(rel).name
        dst = out / name
        if dst.exists():
            continue
        x = sf.read(root / rel, dtype="float64")[0]
        z = gru_mask.enhance(x, 16000, weights=pz["weights"], device="cpu", level_norm=True,
                             level_mode=pz["level_mode"], target_rms=pz["target_rms"])
        mp = sf.read(ROOT / "outputs" / "ext_mpsenet_dns" / split / name, dtype="float64")[0]
        zq = sf.read(ROOT / "outputs" / "ext_zipenhancer" / split / name, dtype="float64")[0]
        write_wav_pcm16(dst, prepost_wave(x, z, mp, zq))
        if i % 50 == 0:
            print(f"prepost {split} {i}/{len(m)}", flush=True)
    return out


# ---------------------------------------------------------------- apply + eval
def source_dir(src: str, split_tag: str) -> Path:
    if src == "p2":
        return ROOT / "outputs" / P2 / split_tag
    if src in EXT:
        return ROOT / "outputs" / EXT[src] / split_tag
    if src == "prepost":
        return build_prepost(split_tag)
    raise ValueError(src)


def apply(src: str, cfg: S.ShapeConfig | None, split_tag: str) -> Path:
    st = stem(src, cfg)
    out = ROOT / "outputs" / st / split_tag
    m, root = manifest(set_dir(split_tag))
    names = [Path(p).name for p in m.noisy_path]
    if out.is_dir() and len(list(out.glob("*.wav"))) == len(names):
        return out
    if src == "clean":
        pairs = [(root / c, out / Path(n).name) for c, n in zip(m.clean_path, m.noisy_path)]
    else:
        sd = source_dir(src, split_tag)
        pairs = [(sd / n, out / n) for n in names]
    for a, b in pairs:
        if b.exists():
            continue
        x = sf.read(a, dtype="float64")[0]
        write_wav_pcm16(b, x if cfg is None else S.shape(x, cfg))
    return out


def eval_csv(st: str, split_tag: str) -> Path:
    split = set_dir(split_tag)
    g = split_tag[len(split) + len("_gain"):] if "_gain" in split_tag else None
    return ROOT / "outputs" / st / (f"eval_{split}_pred" + ("" if g is None else f"_gain{g}") + ".csv")


def run_eval(src: str, cfg: S.ShapeConfig | None, split_tag: str, jobs: int = 2, notes: str = "") -> pd.DataFrame:
    st = stem(src, cfg)
    csv = eval_csv(st, split_tag)
    if not csv.exists():
        pred = apply(src, cfg, split_tag)
        conf = write_config(st, src, cfg)
        split = set_dir(split_tag)
        cmd = [sys.executable, str(ROOT / "scripts" / "eval.py"), "--config", str(conf.relative_to(ROOT)),
               "--split", split, "--pred-dir", str(pred.relative_to(ROOT)), "--jobs", str(jobs),
               "--notes", f"exp/r2-shape {src} {S.config_name(cfg) if cfg else 'none'}" + (f" | {notes}" if notes else "")]
        if "_gain" in split_tag:
            cmd += ["--input-gain-db", split_tag.split("_gain")[1].replace("dB", "")]
        LOG.mkdir(parents=True, exist_ok=True)
        with open(LOG / f"eval_{st}_{split_tag}.log", "w", encoding="utf-8") as f:
            subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    return pd.read_csv(csv).set_index("segment_id")


def p2_csv(split_tag: str) -> pd.DataFrame:
    return pd.read_csv(eval_csv(P2, split_tag)).set_index("segment_id")


def paired(a: pd.Series, b: pd.Series) -> tuple[float, float, float, int]:
    d = (b - a.loc[b.index]).dropna()
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean()), se, float(d.mean() / se) if se > 0 else float("nan"), len(d)


# ---------------------------------------------------------------- screen (selection on gen_unseen3_dev only)
def screen(jobs: int) -> None:
    base = p2_csv(DEV)
    LOG.mkdir(parents=True, exist_ok=True)
    seen: dict[str, tuple[str, S.ShapeConfig | None, float]] = {}

    def score(src, cfg, why):
        key = stem(src, cfg)
        if key not in seen:
            if len(seen) >= MAX_CONFIGS:
                raise SystemExit(f"config cap {MAX_CONFIGS} reached")
            d = run_eval(src, cfg, DEV, jobs, notes=f"screen {why}")
            seen[key] = (src, cfg, float(d.pesq.mean()))
            dm, se, z, n = paired(base.pesq, d.pesq)
            row = {"stem": key, "source": src, "why": why, "pesq": d.pesq.mean(), "snr_db": d.snr_db.mean(),
                   "d_vs_p2": dm, "se": se, "z": z, "n": n,
                   "cfg": json.dumps(None if cfg is None else cfg.as_dict())}
            f = LOG / "screen.csv"
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(f"{key:<45} {why:<22} PESQ {d.pesq.mean():.4f}  d {dm:+.4f} (z {z:+.1f})  SNR {d.snr_db.mean():+.2f}",
                  flush=True)
        return seen[key][2]

    if (LOG / "screen.csv").exists():
        (LOG / "screen.csv").unlink()  # rebuilt from the (cached) eval CSVs in the same order
    score("p2", S.TEAM4_DEFAULT, "team4 default")
    score("p2", S.TEAM4_TUNED, "team4 tuned")
    best = max((S.TEAM4_DEFAULT, S.TEAM4_TUNED), key=lambda c: seen[stem("p2", c)][2])
    for rnd in (1, 2):
        start = best
        for coord, values in GRID.items():
            for v in values:
                score("p2", replace(best, **{coord: v}), f"pass{rnd} {coord}")
            cands = [c for s_, c, _ in seen.values() if s_ == "p2"]
            best = max(cands, key=lambda c: seen[stem("p2", c)][2])
        if best == start:
            break
    # ablations of the best: shelf only / high-pass (+EQ) only
    score("p2", replace(best, hp=0.0, eq_db=None), "ablation shelf only")
    score("p2", replace(best, cut=0.0), "ablation hp only")
    # family: P2's fusion output before the learned post-filter gain, unshaped and with the top 3 P2 configs
    score("prepost", None, "prepost none")
    top = sorted(((v[2], v[1]) for v in seen.values() if v[0] == "p2" and v[1] is not None),
                 key=lambda t: -t[0])[:3]
    for _, c in top:
        score("prepost", c, "prepost top3")
    ranked = sorted(seen.items(), key=lambda kv: -kv[1][2])
    print("\nTop 5 on gen_unseen3_dev (P2 = %.4f):" % base.pesq.mean())
    for k, (src, cfg, p) in ranked[:5]:
        print(f"  {k:<45} {p:.4f}")
    print(f"selected (max mean): {ranked[0][0]}  ({len(seen)} configs)")


# ---------------------------------------------------------------- sanity: clean through the filter
def sanity(ids: list[str], jobs: int) -> None:
    cfgs = [S.TEAM4_DEFAULT, S.TEAM4_TUNED] + [cfg_from_id(i) for i in ids]
    for c in cfgs:
        d = run_eval("clean", c, "validation", jobs, notes="sanity PESQ(clean, shape(clean))")
        print(f"PESQ(clean, shape(clean)) {S.config_name(c):<45} validation {d.pesq.mean():.4f} "
              f"(min {d.pesq.min():.3f})  SNR {d.snr_db.mean():+.2f} dB")


def cfg_from_id(i: str) -> S.ShapeConfig:
    """Inverse of config_name via the written screen log."""
    f = LOG / "screen.csv"
    for _, r in pd.read_csv(f).iterrows():
        if r.stem.split("_", 1)[1] == i:
            return S.config_from_dict(json.loads(r.cfg))
    raise SystemExit(f"{i} not in {f}")


# ---------------------------------------------------------------- gate (gen_test used once, selected config only)
def gate_sets() -> list[str]:
    return list(SECONDARY) + TEST + [f"validation_gain{g}dB" for g in PROBE if g != 0]


def gate(i: str, src: str, jobs: int) -> None:
    cfg = None if i == "none" else cfg_from_id(i)
    for s in gate_sets():
        run_eval(src, cfg, s, jobs, notes="gate")
        print(f"gate {src} {i} {s} done", flush=True)


def report(i: str, src: str) -> None:
    cfg = None if i == "none" else cfg_from_id(i)
    st = stem(src, cfg)
    out = []

    def p(line=""):
        out.append(line)
        print(line)

    p(f"exp/r2-shape gate: {st} vs P2 ({P2}), paired per-file PESQ-WB delta (eval.py per-file CSVs)")
    p(f"shape config: {json.dumps(None if cfg is None else cfg.as_dict())}")
    p("\n| set | n | P2 PESQ / SNR | shaped PESQ / SNR | delta ± SE | z |")
    p("|---|---|---|---|---|---|")
    pool_d, frames = [], []
    for s in list(SECONDARY) + TEST:
        a, b = p2_csv(s), pd.read_csv(eval_csv(st, s)).set_index("segment_id")
        dm, se, z, n = paired(a.pesq, b.pesq)
        p(f"| {s} | {n} | {a.pesq.mean():.4f} / {a.snr_db.mean():+.2f} | {b.pesq.mean():.4f} / {b.snr_db.mean():+.2f} "
          f"| {dm:+.4f} ± {se:.4f} | {z:+.1f} |")
        if s in TEST:
            f = pd.DataFrame({"d": b.pesq - a.loc[b.index].pesq, "set": s, "cat": b.noise_category,
                              "snr": b.target_snr_db, "dsnr": b.snr_db - a.loc[b.index].snr_db})
            frames.append(f)
    f = pd.concat(frames)
    dd = f.d.dropna()
    se = dd.std(ddof=1) / np.sqrt(len(dd))
    pooled = (dd.mean(), se, dd.mean() / se, len(dd))
    p(f"| pooled 5 test sets | {pooled[3]} | | | {pooled[0]:+.4f} ± {pooled[1]:.4f} | {pooled[2]:+.1f} |")
    p(f"\npooled SNR change: {f.dsnr.mean():+.2f} dB")
    p("\nper SNR (pooled 5 test sets):")
    for snr, g in f.groupby("snr"):
        e = g.d.std(ddof=1) / np.sqrt(len(g))
        p(f"  {snr:+5.0f} dB  n {len(g):>4}  delta {g.d.mean():+.4f} ± {e:.4f}  SNR change {g.dsnr.mean():+.2f} dB")
    p("\nper noise category (pooled 5 test sets; share = category's sum of deltas / total sum):")
    tot = f.d.sum()
    cats = f.groupby("cat").d.agg(["count", "mean", "sum"]).sort_values("sum", ascending=False)
    for c, r in cats.iterrows():
        p(f"  {c:<28} n {int(r['count']):>4}  delta {r['mean']:+.4f}  share {r['sum'] / tot:+.2f}")
    top = cats.index[0]
    rest = f[f.cat != top].d
    rse = rest.std(ddof=1) / np.sqrt(len(rest))
    loo = (rest.mean(), rse, rest.mean() / rse, len(rest))
    p(f"  leave out top category ({top}): delta {loo[0]:+.4f} ± {loo[1]:.4f} (z {loo[2]:+.1f}, n {loo[3]})")
    pos_cats = int((cats["mean"] > 0).sum())
    p(f"  categories with delta > 0: {pos_cats} / {len(cats)}")
    p("\nlevel probe (validation, input gain -30/-20/-10/0 dB):")
    probe = {}
    for g in PROBE:
        tag = "validation" if g == 0 else f"validation_gain{g}dB"
        probe[g] = pd.read_csv(eval_csv(st, tag)).pesq.mean()
        p(f"  {g:+d} dB  {probe[g]:.4f}  (P2 {p2_csv(tag).pesq.mean():.4f})")
    rng = max(probe.values()) - min(probe.values())
    p(f"  range {rng:.4f}")
    sec = {s: paired(p2_csv(s).pesq, pd.read_csv(eval_csv(st, s)).set_index("segment_id").pesq)[0] for s in SECONDARY}
    checks = {
        "pooled delta > 0 and z >= 2.5": pooled[0] > 0 and pooled[2] >= 2.5,
        "leave-top-category-out delta > 0 and z >= 2": loo[0] > 0 and loo[2] >= 2,
        "validation delta >= -0.03": sec["validation"] >= -0.03,
        "val_remix delta >= -0.02": sec["val_remix"] >= -0.02,
        "level probe range <= 0.02": rng <= 0.02,
    }
    p("\ngate (rule in docs/experiments/r2_shape.md, fixed before the screen):")
    for k, v in checks.items():
        p(f"  {'PASS' if v else 'FAIL'}  {k}")
    p(f"RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")
    (LOG / f"gate_{st}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- diag: same filter on plain enhancer outputs
def diag(ids: list[str], jobs: int) -> None:
    """Not selection: does the filter hurt only P2 (PESQ-trained output) or any enhancer? gen_unseen3_dev."""
    cfgs = [S.TEAM4_DEFAULT, S.TEAM4_TUNED] + [cfg_from_id(i) for i in ids]
    for src, d in EXT.items():
        base = pd.read_csv(ROOT / "outputs" / d / f"eval_{DEV}_pred.csv").set_index("segment_id")
        print(f"diag {src} unshaped {DEV} {base.pesq.mean():.4f}  SNR {base.snr_db.mean():+.2f}")
        for c in cfgs:
            e = run_eval(src, c, DEV, jobs, notes="diag (not selection)")
            dm, se, z, n = paired(base.pesq, e.pesq)
            print(f"diag {src} {S.config_name(c):<45} {e.pesq.mean():.4f}  d {dm:+.4f} (z {z:+.1f})  "
                  f"SNR {e.snr_db.mean():+.2f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("screen", "sanity", "gate", "report", "diag"))
    ap.add_argument("ids", nargs="*", help="config id(s) (gate/report: exactly one; sanity: extra ones)")
    ap.add_argument("--source", default="p2", choices=("p2", "prepost"))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.stage == "screen":
        screen(a.jobs)
    elif a.stage == "sanity":
        sanity(a.ids, a.jobs)
    elif a.stage == "diag":
        diag(a.ids, a.jobs)
    elif a.stage == "gate":
        gate(a.ids[0], a.source, a.jobs)
    else:
        report(a.ids[0], a.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
