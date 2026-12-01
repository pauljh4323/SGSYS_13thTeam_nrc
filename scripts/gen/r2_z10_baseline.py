"""G_unseen2_test baseline (exp/r2-ext z10): per-model PESQ / SNR overall, per corpus and per input SNR, the noisy
input reference (pesq - delta_pesq), and paired deltas between models, from the eval.py per-file CSVs
outputs/<name>/eval_<split>.csv. Writes logs/r2_z10_baseline.txt.
Run: python -I scripts/gen/r2_z10_baseline.py [--split gen_unseen2_test] [--models gru_v8p2zw80 gru_v8p2z9b]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="gen_unseen2_test")
    ap.add_argument("--models", nargs="+", default=["gru_v8p2zw80", "gru_v8p2z9b"])
    ap.add_argument("--out", default="logs/r2_z10_baseline.txt")
    args = ap.parse_args(argv)
    d = {m: pd.read_csv(REPO / "outputs" / m / f"eval_{args.split}.csv").set_index("segment_id").sort_index()
         for m in args.models}
    man = pd.read_csv(REPO / "data" / "gen" / args.split / "samples.csv").set_index("segment_id")
    for x in d.values():  # eval.py rows carry no noise_collection: take it from the set's manifest
        x["noise_collection"] = man.loc[x.index, "noise_collection"].values
    ref = d[args.models[0]]
    for m, x in d.items():
        assert x.index.equals(ref.index) and x.pesq.notna().all(), m
    noisy = ref.pesq - ref.delta_pesq
    snr_in = ref.snr_db - ref.delta_snr_db
    out = [f"{args.split}: {len(ref)} files; corpora {ref.noise_collection.value_counts().to_dict()}; "
           f"SNR {ref.target_snr_db.value_counts().sort_index().to_dict()}", ""]
    cols = ["overall"] + sorted(ref.noise_collection.unique()) + [f"{s:g} dB" for s in sorted(ref.target_snr_db.unique())]

    def row(name, pesq, snr):
        vals = [f"{pesq.mean():.3f} / {snr.mean():.2f}"]
        vals += [f"{pesq[ref.noise_collection == c].mean():.3f}" for c in sorted(ref.noise_collection.unique())]
        vals += [f"{pesq[ref.target_snr_db == s].mean():.3f}" for s in sorted(ref.target_snr_db.unique())]
        return "| " + " | ".join([name] + vals) + " |"

    out.append("| model | " + " | ".join(cols) + " |")
    out.append("|" + "---|" * (len(cols) + 1))
    out.append(row("noisy input", noisy, snr_in))
    for m, x in d.items():
        out.append(row(m, x.pesq, x.snr_db))
    out.append("")
    base = args.models[0]
    for m in args.models[1:]:
        dl = d[m].pesq - d[base].pesq
        se = dl.std(ddof=1) / np.sqrt(len(dl))
        out.append(f"paired {m} - {base}: {dl.mean():+.4f} +- {1.96 * se:.4f} (z {dl.mean() / se:.1f}); per corpus "
                   + ", ".join(f"{c} {dl[ref.noise_collection == c].mean():+.4f}"
                               for c in sorted(ref.noise_collection.unique())))
    text = "\n".join(out)
    (REPO / args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
