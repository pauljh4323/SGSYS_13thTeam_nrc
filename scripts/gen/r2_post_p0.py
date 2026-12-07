"""exp/r2-post P0 (diagnostic only, never submitted): team 10's released post-filters on cached z11a outputs.

Team 10 (HDS-program/deep-learning-noise-reduction-challenge, tag submission-3b, commit 09d31fb) has no licence, so
nothing of theirs is copied into this repo: their denoise.py and weights stay in data_ext/repos/team10_sub3b (git-ignored)
and are loaded from there at run time (PostNet, project, apply_postnets). Their post-nets expect K model outputs plus
an ensemble; here every model slot and the ensemble are the LS-projected z11a output ("z11a alone as their ensemble").
Variants written (16-bit PCM, peak guard 0.999 as in their writer):
  r2post_p0_v2, r2post_p0_v2aug (6-channel nets), r2post_p0_v3 (7-channel net), r2post_p0_all (their combine():
  mean of the 6-ch group and the 7-ch group, projected).
Run (env nrc): python scripts/gen/r2_post_p0.py --split gen_unseen3_dev --team10 data_ext/repos/team10_sub3b
Then score each with scripts/eval.py --config configs/post/<variant>.yaml --split <split> --pred-dir outputs/<variant>/<split>.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "gen"))
from ext_infer import split_files  # noqa: E402

VARIANTS = ("v2", "v2aug", "v3", "all")


def load_team10(path: Path):
    spec = importlib.util.spec_from_file_location("team10_denoise", path / "denoise.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nets = {}
    for v in ("v2", "v2aug", "v3"):
        state = torch.load(path / "weights" / f"postnet_{v}_seed0.pt", map_location="cpu", weights_only=True)
        cin = (state["body.0.weight"].shape[1] - 1) // 2
        net = mod.PostNet(cin=cin)
        net.load_state_dict(state)
        nets[v] = (net.eval(), cin)
    return mod, nets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--team10", default=str(REPO / "data_ext" / "repos" / "team10_sub3b"))
    ap.add_argument("--base", default="gru_v8p2z11a")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    mod, nets = load_team10(Path(a.team10))
    root, df = split_files(a.split)
    zdir = REPO / "outputs" / a.base / a.split / "noisy"
    outd = {v: REPO / "outputs" / f"r2post_p0_{v}" / a.split for v in VARIANTS}
    for d in outd.values():
        d.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(df.itertuples()):
        name = Path(r.noisy_path).name
        w, sr = sf.read(str(root / r.noisy_path), dtype="float64")
        z, sr2 = sf.read(str(zdir / name), dtype="float64")
        assert sr == sr2 == 16000 and len(w) == len(z), name
        zp = mod.project(w, z)
        ys = {}
        for v, (net, cin) in nets.items():
            k = cin - 2
            ys[v] = mod.apply_postnets([net], "cpu", w, np.stack([zp] * k), zp)
        g6 = np.mean([ys["v2"], ys["v2aug"]], 0)
        ys["all"] = mod.project(w, np.mean([g6, ys["v3"]], 0))
        for v, y in ys.items():
            y = np.nan_to_num(y)
            pk = float(np.abs(y).max())
            if pk > 0.999:
                y = y * (0.999 / pk)
            sf.write(str(outd[v] / name), y, 16000, subtype="PCM_16")
        if (i + 1) % 50 == 0:
            print(f"{a.split}: {i + 1}/{len(df)}", flush=True)
    print(f"{a.split}: done {len(df)} files -> " + ", ".join(str(d.relative_to(REPO)) for d in outd.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
