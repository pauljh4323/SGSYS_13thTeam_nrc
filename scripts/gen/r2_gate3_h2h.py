"""exp/r2-gate3: descriptive head-to-head P2-ens vs P3a (paired per file; not part of any committed rule)."""
import numpy as np
import pandas as pd

P = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test"]
ds = {}
for s in P + ["gen_low", "validation", "val_remix", "gen_unseen3_dev"]:
    a = pd.read_csv(f"outputs/r2g3_p2ens/eval_{s}_pred.csv").set_index("segment_id").pesq
    b = pd.read_csv(f"outputs/r2g3_p3a/eval_{s}_pred.csv").set_index("segment_id").pesq
    ds[s] = a - b.loc[a.index]
for s, d in list(ds.items()) + [("pooled 4 test", pd.concat([ds[s] for s in P]))]:
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"p2ens - p3a {s:16s} {d.mean():+.4f} (z {d.mean() / se:+.1f}, n {len(d)})")
