"""Overlap check for the z10 corpora (WHAM! / UrbanSound8K / FSD50K-eval) against everything we already use
(exp/r2-ext). Same method as scripts/gen/check_overlap.py (Haitsma-Kalker fingerprints, BER < 0.35 over >= 120 valid
frames ~ 2 s, top-5 candidate alignments by exact sub-fingerprint votes), with the lookups batched.

Index: every old corpus file (DEMAND / ESC-50 / MUSAN, all splits including gen_dev / gen_test and excluded files)
plus every new file. Queries:
  A. the 1460 challenge noise estimates (train + validation noisy - clean; analysis only) -> matches to new files;
  B. every new file in 3 s windows (hop 3 s, at most 20 per file) against all other recordings, old and new
     (skipping the same file and the same original recording: WHAM! File ID, US8K fsID, ESC-50 src_file);
  C. exact freesound id collisions: US8K fsID / FSD50K id vs ESC-50 src_file and each other.
Exclusion rule: only the NEW member of a match is excluded (the old splits, G_unseen / G_multi / G_low stay
byte-identical); a new-new match excludes both. Positive control: 40 random new-file windows at -6 dB + white noise
at 15 dB SNR must match their own file.
Writes splits/gen/overlap_matches_new.csv, splits/gen/excluded_new.txt, logs/gen_overlap_new.txt.
Run: python -I scripts/gen/check_overlap_new.py

exp/r2-final z12 (--tag z12): "old" = the six z10 corpora (DEMAND / ESC-50 / MUSAN / WHAM! / US8K / FSD50K, all
splits including gen_dev / gen_test / excluded files), "new" = CochlScene + TAU 2020 Mobile. Same index, queries A and
B (same-recording skip: CochlScene user, TAU location) and exclusion rule; query C (freesound ids) has no z12 rows.
Writes splits/gen/overlap_matches_z12.csv, splits/gen/excluded_z12.txt, logs/gen_overlap_z12.txt.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "src")]
from check_overlap import BER_MAX, MAX_HITS, MIN_FRAMES, TOP, Index, windows  # noqa: E402
from noiselib import CORPORA, CORPORA_NEW, CORPORA_Z12, REPO, ber, fingerprint, list_corpus, read_noise  # noqa: E402

TAGS = {  # tag -> (old corpora, new corpora, output suffix)
    "z10": (CORPORA, CORPORA_NEW, "new"),
    "z12": (CORPORA + CORPORA_NEW, CORPORA_Z12, "z12"),
}
from nrc.io import load_manifest, read_row, resolve_data_root  # noqa: E402


class FastIndex(Index):
    def query(self, q, qv, skip=None):
        """skip: vectorised predicate on an array of file indices (True = ignore), applied before ranking."""
        t = np.flatnonzero(qv)
        if t.size == 0:
            return (1.0, -1, 0, 0)
        lo = np.searchsorted(self.sub, q[t], "left")
        hi = np.searchsorted(self.sub, q[t], "right")
        n = hi - lo
        ok = (n > 0) & (n <= MAX_HITS)
        if not ok.any():
            return (1.0, -1, 0, 0)
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo[ok], hi[ok])])
        tt = np.repeat(t[ok], n[ok])
        f, off = self.fid[idx], self.pos[idx] - tt
        if skip is not None:
            keep = ~skip(f)
            f, off = f[keep], off[keep]
        votes = Counter(zip(f.tolist(), off.tolist()))
        best = (1.0, -1, 0, 0)
        for (fi, o), _ in votes.most_common(TOP):
            r, rv = self.fps[fi]
            a, b = max(0, -o), min(q.size, r.size - o)
            if b - a <= 0:
                continue
            m = int((qv[a:b] & rv[a + o:b + o]).sum())
            e = ber(q[a:b], qv[a:b], r[a + o:b + o], rv[a + o:b + o])
            if m >= MIN_FRAMES and e < best[0]:
                best = (e, fi, m, o)
        return best


def recording(f: dict) -> str:
    """Original-recording key used for the same-recording skip."""
    if f["corpus"] == "wham":
        return f"wham:{f['fold']}"             # File ID
    if f["corpus"] in ("esc50", "us8k"):
        return f"{f['corpus']}:{f['group']}"   # freesound source id
    if f["corpus"] in CORPORA_Z12:
        return f"{f['corpus']}:{f['group']}"   # CochlScene user / TAU recording location
    return f"{f['corpus']}:{f['rel']}"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", choices=tuple(TAGS), default="z10")
    args = ap.parse_args(argv)
    old_corpora, new_corpora, suffix = TAGS[args.tag]
    t0 = time.time()
    old = [f for c in old_corpora for f in list_corpus(c)]
    new = [f for c in new_corpora for f in list_corpus(c)]
    files = old + new
    n_old = len(old)
    rec_names = [recording(f) for f in files]
    rec_code = {r: k for k, r in enumerate(sorted(set(rec_names)))}
    rec = np.array([rec_code[r] for r in rec_names])
    log = [f"index: {len(files)} files " + str(dict(Counter(f['corpus'] for f in files)))]
    idx = FastIndex(files)
    log.append(f"index sub-fingerprints: {idx.sub.size} ({time.time() - t0:.0f} s)")
    rows = []

    # positive control on new files
    rng = np.random.default_rng(0)
    ok, ctrl = 0, rng.choice(np.arange(n_old, len(files)), 40, replace=False)
    for i in ctrl:
        x = read_noise(files[i]["rel"])
        s0 = int(rng.integers(0, max(1, x.size - 3 * 16000)))
        w = x[s0:s0 + 3 * 16000] * 10 ** (-6 / 20)
        w = w + rng.standard_normal(w.size) * np.sqrt(np.mean(w ** 2) / 10 ** 1.5)
        e, f, m, _ = idx.query(*fingerprint(w))
        ok += int(f == i and e < BER_MAX)
    log.append(f"positive control: {ok}/40 new-file windows matched their own file (BER < {BER_MAX})")

    # A. challenge noise vs new files
    root = resolve_data_root(None)
    best_a = []
    for split in ("train", "validation"):
        df = load_manifest(root, split)
        for _, r in df.iterrows():
            n = read_row(root, r, "noisy") - read_row(root, r, "clean")
            e, f, m, off = idx.query(*fingerprint(n), skip=lambda j: j < n_old)  # new files only
            best_a.append(e)
            if e < BER_MAX:
                rows.append({"query": f"{split}/{r.segment_id}", "query_kind": "challenge",
                             "query_meta": f"{r.noise_collection}|{r.noise_category}|{r.noise_code}",
                             "match": files[f]["rel"], "match_corpus": files[f]["corpus"], "ber": e, "frames": m,
                             "offset": off})
    log.append(f"A challenge queries vs new files: {len(best_a)}; matches {sum(x < BER_MAX for x in best_a)}; "
               f"best BER min {min(best_a):.3f} / 1st pct {np.percentile(best_a, 1):.3f} / median "
               f"{np.median(best_a):.3f} ({time.time() - t0:.0f} s)")

    # B. new files vs all other recordings
    best_b, nq = [], 0
    for i in range(n_old, len(files)):
        fq = files[i]
        same = (lambda j, i=i: (j == i) | (rec[j] == rec[i]))
        for w in windows(read_noise(fq["rel"])):
            nq += 1
            e, f, m, off = idx.query(*fingerprint(w), skip=same)
            best_b.append(e)
            if e < BER_MAX:
                rows.append({"query": fq["rel"], "query_kind": "corpus", "query_meta": fq["corpus"],
                             "match": files[f]["rel"], "match_corpus": files[f]["corpus"], "ber": e, "frames": m,
                             "offset": off})
        if (i - n_old) % 2000 == 0:
            print(f"  B {i - n_old}/{len(new)} files, {nq} windows, {time.time() - t0:.0f} s", flush=True)
    log.append(f"B new-file window queries: {nq}; matching windows {sum(x < BER_MAX for x in best_b)}; "
               f"best BER 1st pct {np.percentile(best_b, 1):.3f} / median {np.median(best_b):.3f} "
               f"({time.time() - t0:.0f} s)")

    # C. exact freesound ids
    fsid = {}
    for f in files:
        if f["corpus"] in ("esc50", "us8k"):
            fsid.setdefault(str(f["group"]), []).append(f)
        elif f["corpus"] == "fsd50k":
            fsid.setdefault(str(f["fold"]), []).append(f)
    n_c = 0
    for k, fs in fsid.items():
        corp = {f["corpus"] for f in fs}
        if len(corp) < 2:
            continue
        for f in fs:
            if f["corpus"] in new_corpora:
                other = next(g for g in fs if g["corpus"] != f["corpus"])
                rows.append({"query": f["rel"], "query_kind": "freesound_id", "query_meta": f["corpus"],
                             "match": other["rel"], "match_corpus": other["corpus"], "ber": 0.0, "frames": 0,
                             "offset": 0})
                n_c += 1
    log.append(f"C freesound-id collisions (new-file rows): {n_c}")

    out = REPO / "splits" / "gen"
    m = pd.DataFrame(rows, columns=["query", "query_kind", "query_meta", "match", "match_corpus", "ber", "frames",
                                    "offset"])
    m.to_csv(out / f"overlap_matches_{suffix}.csv", index=False, float_format="%.4f")
    new_rels = {f["rel"] for f in new}
    excl = ({r for r in m["query"] if r in new_rels} | {r for r in m["match"] if r in new_rels})
    (out / f"excluded_{suffix}.txt").write_text("".join(f"{e}\n" for e in sorted(excl)), encoding="utf-8")
    log.append(f"excluded new-corpus files: {len(excl)} " + str(dict(Counter(e.split('/')[0] for e in excl))))
    if len(m):
        log.append(m.groupby(["query_kind", "query_meta", "match_corpus"]).size().to_string())
    text = "\n".join(log)
    (REPO / "logs" / f"gen_overlap_{suffix}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
