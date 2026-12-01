"""Summarise scan.csv: crashes per pass/file, score determinism, match to eval.py rows."""
import sys
from pathlib import Path

import pandas as pd

repo = Path(sys.argv[1])
d = pd.read_csv(repo / "logs/r2_pesq_crash/scan.csv", dtype={"stdout": str})
d["score"] = pd.to_numeric(d["stdout"], errors="coerce")
d["bad"] = (d.exit_code != "0x00000000") | d.score.isna()
print(f"calls {len(d)}, passes {d['pass'].nunique()}, files {d.segment_id.nunique()}")
print("bad per pass:", d.groupby("pass").bad.sum().to_dict())
bad = d[d.bad]
print(f"bad calls {len(bad)}")
if len(bad):
    print(bad[["pass", "split", "segment_id", "exit_code", "stdout", "stderr", "free_phys_mb", "free_commit_mb"]]
          .to_string())
    print("files with >1 bad call:", bad.segment_id.value_counts()[lambda s: s > 1].to_dict())
ok = d[~d.bad]
spread = ok.groupby("segment_id").score.agg(["min", "max", "count"])
spread["range"] = spread["max"] - spread["min"]
nd = spread[spread.range > 0]
print(f"files with non-identical scores across passes: {len(nd)}")
if len(nd):
    print(nd.sort_values("range", ascending=False).head(20).to_string())
# compare to eval.py (in-memory 16-bit) rows
ev = pd.concat([pd.read_csv(repo / f"outputs/gru_v8p2z9b/eval_{s}.csv") for s in ("validation", "gen_low")])
m = spread.join(ev.set_index("segment_id").pesq)
diff = (m["min"] - m.pesq).abs()
print(f"vs eval.py pesq: max |diff| {diff.max():.2e}, n>1e-9: {(diff > 1e-9).sum()} of {len(m)}")
for s in ("validation", "gen_low"):
    print(s, "mean pesq (scan)", round(ok[ok.split == s].groupby("segment_id").score.first().mean(), 4))
