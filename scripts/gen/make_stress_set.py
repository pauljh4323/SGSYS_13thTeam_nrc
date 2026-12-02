"""Stress set data/gen/stress (exp/r2-ext, CJY review; information only, never for gating).

Attribution: the seven stress types follow the description in experiments/HISTORY.md section 5 by CHOI JUNYEONG
(team 13, branch CJY-noise-reduction, commit e1ce987). Their generator is not committed; this is our implementation
of that description (parameters ours), see docs/cjy_review.md.

7 types x 40 files = 280, clean = challenge validation clean (file j mod 164), seed 3032. Real noise comes only from the
gen_test noise lists of the six external corpora (splits/gen/<corpus>_gen_test.txt; never in any training pool),
made active with scripts/gen/noiselib.py active_noise and excerpted with loop_excerpt.
  two_noises       two real noises from different corpora, second at U(-10, 0) dB re the first, total SNR {0, 5} dB
  very_low_snr     one real noise at -15 / -10 dB
  quiet            one real noise at {0, 5, 10} dB, then clean and mixture scaled together to mixture RMS -45 dBFS
  clipping         one real noise at {5, 10} dB; noisy = clip(g mix, +-1) / g with g set so 3 % of samples clip;
                   clean unchanged (reference is the unclipped clean)
  short_noise      one real noise only inside a random 1 s window (10 ms raised-cosine edges), SNR {-5, 0, 5} dB
                   measured on the whole file
  telephone        one real noise at {0, 5, 10} dB, then mixture and clean both band-passed 300-3400 Hz
                   (8th-order Butterworth, zero-phase); reference = band-passed clean
  real_noise_tone  one real noise + a steady tone U(200, 3000) Hz at -6 dB re the noise, total SNR {0, 5, 10} dB
target_snr_db is the nominal SNR (for clipping / telephone the SNR check is skipped).
Run: python -I scripts/gen/make_stress_set.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "src")]
from make_v3_sets import N, PEAK, REPO, SR, load_validation, mix, write_set  # noqa: E402
from noiselib import ALL_CORPORA, active_noise, loop_excerpt, read_noise  # noqa: E402

TYPES = ("two_noises", "very_low_snr", "quiet", "clipping", "short_noise", "telephone", "real_noise_tone")
PER_TYPE = 40
SEED = 3032


class NoisePool:
    """Lazy gen_test noise pool: random file of a corpus, active segment, random excerpt."""

    def __init__(self):
        self.lists = {c: (REPO / "splits" / "gen" / f"{c}_gen_test.txt").read_text(encoding="utf-8").split()
                      for c in ALL_CORPORA}
        self.cache: dict[str, np.ndarray | None] = {}

    def draw(self, rng, corpus=None):
        for _ in range(50):
            c = corpus or ALL_CORPORA[int(rng.integers(len(ALL_CORPORA)))]
            rel = self.lists[c][int(rng.integers(len(self.lists[c])))]
            if rel not in self.cache:
                self.cache[rel] = active_noise(read_noise(rel))[0]
            x = self.cache[rel]
            if x is not None:
                off = int(rng.integers(0, max(1, x.size - N + 1))) if x.size >= N else int(rng.integers(x.size))
                return c, rel, loop_excerpt(x, N, off)
        raise RuntimeError("no active gen_test noise found")


def unit(x):
    return x / np.sqrt(np.mean(x ** 2))


def make(kind, rng, c, pool):
    """-> (clean, noisy, snr, category, code, verify_snr)."""
    if kind == "two_noises":
        ca, ra, na = pool.draw(rng)
        cb, rb, nb = pool.draw(rng, rng.choice([x for x in ALL_CORPORA if x != ca]))
        n = unit(na) + unit(nb) * 10 ** (rng.uniform(-10, 0) / 20)
        snr = float(rng.choice([0, 5]))
        cc, y, _ = mix(c, n, snr)
        return cc, y, snr, f"{ca}+{cb}", f"{Path(ra).stem}+{Path(rb).stem}", True
    corp, rel, n = pool.draw(rng)
    code = Path(rel).stem
    if kind == "very_low_snr":
        snr = float(rng.choice([-15, -10]))
        cc, y, _ = mix(c, n, snr)
        return cc, y, snr, corp, code, True
    if kind == "quiet":
        snr = float(rng.choice([0, 5, 10]))
        cc, y, _ = mix(c, n, snr)
        g = 10 ** (-45 / 20) / np.sqrt(np.mean(y ** 2))
        return cc * g, y * g, snr, corp, code, True
    if kind == "clipping":
        snr = float(rng.choice([5, 10]))
        cc, y, _ = mix(c, n, snr)
        g = 1.0 / np.quantile(np.abs(y), 0.97)            # 3 % of samples above 1 after the gain
        yc = np.clip(g * y, -1.0, 1.0) / g
        s = min(1.0, PEAK / max(np.abs(yc).max(), np.abs(cc).max()))
        return cc * s, yc * s, snr, corp, code, False
    if kind == "short_noise":
        snr = float(rng.choice([-5, 0, 5]))
        w = np.zeros(N)
        a = int(rng.integers(0, N - SR + 1))
        w[a:a + SR] = 1.0
        e = int(0.01 * SR)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
        w[a:a + e], w[a + SR - e:a + SR] = ramp, ramp[::-1]
        cc, y, _ = mix(c, n * w, snr)
        return cc, y, snr, corp, code, True
    if kind == "telephone":
        snr = float(rng.choice([0, 5, 10]))
        cc, y, _ = mix(c, n, snr)
        sos = butter(8, [300, 3400], btype="bandpass", fs=SR, output="sos")
        cb, yb = sosfiltfilt(sos, cc), sosfiltfilt(sos, y)
        s = min(1.0, PEAK / max(np.abs(yb).max(), np.abs(cb).max()))
        return cb * s, yb * s, snr, corp, code, False
    if kind == "real_noise_tone":
        f = rng.uniform(200, 3000)
        tone = np.sin(2 * np.pi * f * np.arange(N) / SR + rng.uniform(0, 2 * np.pi))
        nt = unit(n) + unit(tone) * 10 ** (-6 / 20)
        snr = float(rng.choice([0, 5, 10]))
        cc, y, _ = mix(c, nt, snr)
        return cc, y, snr, corp, f"{code}+tone{f:.0f}Hz", True
    raise ValueError(kind)


def main() -> int:
    df, clean = load_validation()
    rng = np.random.default_rng(SEED)
    pool = NoisePool()
    items, snr_items = [], []
    for t, kind in enumerate(TYPES):
        for k in range(PER_TYPE):
            j = t * PER_TYPE + k
            i = j % len(df)
            cc, y, snr, cat, code, ver = make(kind, rng, clean[i], pool)
            it = {"sid": f"{df.segment_id[i]}_st{t}{k:02d}", "clean": cc, "noisy": y, "noise_category": kind,
                  "noise_collection": cat, "noise_code": code, "noise_difficulty": "stress",
                  "target_snr_db": snr, "clean_id": df.segment_id[i]}
            items.append(it)
            if ver:
                snr_items.append(it)
    # SNR check on the types where it is defined (computed before writing; 16-bit rounding is checked by write_set
    # on the whole set only when every item has a defined SNR, so do it here in float)
    errs = [abs(10 * np.log10(np.sum(it["clean"] ** 2) / np.sum((it["noisy"] - it["clean"]) ** 2)) - it["target_snr_db"])
            for it in snr_items]
    assert max(errs) < 0.01, f"stress: SNR error {max(errs):.4f} dB"
    msg = write_set("stress", items, verify_snr=False) + f"; max |SNR err| (float, {len(errs)} files) {max(errs):.4f} dB"
    with open(REPO / "logs" / "gen_sets.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
