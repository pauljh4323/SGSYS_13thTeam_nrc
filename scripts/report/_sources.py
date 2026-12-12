"""Shared inputs for the final-report asset scripts (scripts/report/).

Everything is read, nothing is computed from audio here:
- results/experiments.csv from several git refs (union, identical rows de-duplicated) plus the working tree, because the
  round-2 rows live on different exp/* branches. Only rows with a clean commit hash are used (no "-dirty", no "unknown").
- docs/*.md and logs/train_log_*.csv from the ref that holds them (`git show <ref>:<path>`).
- per-file eval CSVs: make_assets.py reads only the committed copies results/perfile/<model>/<split>.csv
  (perfile_csv, fails if one is missing); make_listening.py still searches git-ignored output folders (find_perfile).
"""
from __future__ import annotations

import csv
import io
import math
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Refs whose results/experiments.csv is merged. Order matters only for reporting; identical rows are de-duplicated.
# Refs that do not exist locally (e.g. exp/r2-gate3 before it is fetched) are skipped.
DEFAULT_REFS = ("exp/r2-final", "exp/r2-dpesq", "exp/r2-ens", "exp/r2-soup", "exp/r2-mpost", "exp/r2-diag",
                "exp/r2-aug", "exp/r2-ext", "exp/r2-ideas", "exp/r2-z13", "exp/r2-post", "exp/r2-p3",
                "exp/r2-gate3")
CLEAN_HASH = re.compile(r"^[0-9a-f]{7,40}$")


def git_show(ref: str, path: str) -> str | None:
    """File content at ref, or None if the ref or path does not exist."""
    try:
        out = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=REPO, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        return None
    return out.stdout.decode("utf-8-sig")


def read_text(path: str, refs: tuple[str, ...] = ()) -> tuple[str | None, str]:
    """Working-tree file if present, else the first ref holding it. Returns (text, source label)."""
    p = REPO / path
    if p.is_file():
        return p.read_text(encoding="utf-8-sig"), f"{path} (working tree)"
    for ref in refs:
        t = git_show(ref, path)
        if t is not None:
            return t, f"{ref}:{path}"
    return None, path


def _f(x: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


@dataclass
class Row:
    date: str
    hash: str
    config: str
    split: str
    n: int
    pesq: float
    snr: float
    per_snr: dict = field(default_factory=dict)  # target SNR dB (int) -> PESQ
    notes: str = ""
    source: str = ""
    method: str = ""

    @property
    def clean(self) -> bool:
        return bool(CLEAN_HASH.match(self.hash))


def parse_rows(text: str, source: str) -> list[Row]:
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        notes = r.get("notes", "") or ""
        sp = re.search(r"split=(\S+)", notes)
        nn = re.search(r"\bn=(\d+)", notes)
        snr = re.search(r"\bsnr=(-?[\d.]+)", notes)
        per = {}
        for col, db in (("pesq_0db", 0), ("pesq_5db", 5), ("pesq_10db", 10), ("pesq_15db", 15)):
            v = _f(r.get(col))
            if not math.isnan(v):
                per[db] = v
        for m in re.finditer(r"pesq@(-?\d+)dB=([\d.]+)", notes):
            per[int(m.group(1))] = float(m.group(2))
        rows.append(Row(r["date"], r["git_hash"], r["config"], sp.group(1) if sp else "?",
                        int(nn.group(1)) if nn else 0, _f(r["pesq_mean"]), _f(snr.group(1)) if snr else math.nan,
                        per, notes, source, r.get("method", "") or ""))
    return rows


class Results:
    """Union of experiments.csv rows; lookup returns the newest clean row per (config, split)."""

    def __init__(self, refs=DEFAULT_REFS):
        self.sources = []
        seen = set()
        self.rows: list[Row] = []
        texts = [("working tree", (REPO / "results/experiments.csv").read_text(encoding="utf-8-sig"))]
        texts += [(ref, git_show(ref, "results/experiments.csv")) for ref in refs]
        for src, text in texts:
            if text is None:
                continue
            self.sources.append(src)
            for row in parse_rows(text, src):
                key = (row.date, row.hash, row.config, row.split, row.pesq, row.notes)
                if key in seen:
                    continue
                seen.add(key)
                self.rows.append(row)

    def get(self, config: str, split: str, allow_dirty: bool = False, method: str | None = None) -> Row | None:
        cand = [r for r in self.rows if r.config == config and r.split == split and (r.clean or allow_dirty)
                and (method is None or r.method == method)]
        if not cand:
            return None
        cand.sort(key=lambda r: (r.clean, r.date))  # prefer clean, then newest
        return cand[-1]

    def has(self, config: str) -> bool:
        return any(r.config == config and r.clean for r in self.rows)


# ----------------------------------------------------------------------------------------------------- hidden scores
def hidden_scores(leaderboard_md: str, submissions_md: str) -> dict[str, tuple[str, float | None]]:
    """config -> (submission tag, hidden PESQ or None if the score is not in docs/leaderboard.md yet).

    Scores come only from the "Calibration" table of docs/leaderboard.md (the single home of standings);
    submitted-but-unscored versions come from the bold submission tags in docs/submissions.md.
    """
    out: dict[str, tuple[str, float | None]] = {}
    for m in re.finditer(r"^\|\s*(sub-\d{8})\s*=\s*([a-z]\w+)[^|]*\|[^|]*\|[^|]*\|\s*([\d.]+)\s*\|", leaderboard_md, re.M):
        out[m.group(2)] = (m.group(1), float(m.group(3)))
    for line in submissions_md.splitlines():
        m = re.search(r"\*\*submission tag (sub-\d{8})\*\*", line)
        if not m or "not submitted" in line:
            continue
        g = re.search(r"\|\s*(gru_v\w+?) \+ rms_norm", line)
        if g and g.group(1) not in out:
            out[g.group(1)] = (m.group(1), None)
    return out


# ----------------------------------------------------------------------------------------------------- per-file CSVs
PERFILE = REPO / "results/perfile"


def perfile_csv(model: str, split: str) -> Path:
    """Committed per-file eval CSV (copy of outputs/<config>/eval_<split>.csv); raises if it is missing."""
    p = PERFILE / model / f"{split}.csv"
    if not p.is_file():
        raise FileNotFoundError(f"per-file CSV missing: {p.relative_to(REPO).as_posix()} "
                                f"(copy outputs/{model}/eval_{split}.csv there and commit it)")
    return p


def find_perfile(config: str, split: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        for name in (f"eval_{split}.csv", f"eval_{split}_pred.csv"):
            p = d / config / name
            if p.is_file():
                return p
    return None


def manifest(split: str) -> Path | None:
    if split == "validation":
        p = REPO / "data/noise_reduction_challenge/validation/samples.csv"
    elif split == "val_remix":
        p = REPO / "data/val_remix/samples.csv"
    else:
        p = REPO / "data/gen" / split / "samples.csv"
    return p if p.is_file() else None
