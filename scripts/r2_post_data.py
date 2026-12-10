"""exp/r2-post training cache: ~8000 3 s mixtures with z11a, MP-SENet DNS and ZipEnhancer outputs (Colab GPU).

Mixtures (rule in docs/exp_r2_post.md): nrc.data.remix.RemixData ext_mix over the challenge **train** split only
(clean = challenge train clean, p_libri 0; noise = train_pool external noise of the six z10 corpora (DEMAND, ESC-50,
MUSAN, WHAM!, UrbanSound8K, FSD50K-eval; CochlScene / TAU are left out so G_unseen3 stays an unseen family) with
probability 0.6, else challenge train noise; synthetic noise 0.15 and shape EQ 0.5 as z11a), SNR U(-5, 15) dB,
second noise p 0.3 at U(-10, 0) dB, clean speed (p 0.5, 0.9-1.1) and EQ (p 0.5, +-6 dB); then a level gain
U(-35, +5) dB with a 0.99 peak guard and 16-bit quantisation of the mixture (as a real input file).
No validation / dev / test audio is read. noise_check.csv is not used (absent on Colab, as for z11a's training).

Stage "mix" (env with torch + this repo): per chunk of --chunk mixtures, z11a (gru_mask rms_norm, weights/gru_v8p2z11a.pt)
and MP-SENet g_best_dns (repo code + checkpoint from --mpsenet) on the quantised mixture.
Stage "zip" (env with modelscope): ZipEnhancer pipeline (--zip-model) on the same quantised mixtures.
Stored per chunk c in --out: chunk_CCC_mix.npz (noisy: the exact int16 mixture; clean, z11a, mpdns: float16, each
divided by rms(noisy); meta: level gain dB, 20 log10 rms(noisy)) and chunk_CCC_zip.npz (zip, float16, / rms(noisy)). Files are written to a .tmp name and
renamed, so a rerun resumes at the first missing chunk (fail loud on any non-finite / wrong-length output).
Stages "check_mix" / "check_zip" (run first, fail loud): the same models on the first --check-n files of
<--dev>/validation.npz (nrc_post package) must match our locally cached CPU outputs (waveform corr >= 0.995).
exp/r2-p3 (docs/experiments/r2_p3.md): --chunks START:END builds chunks START..END-1 (default 0:n/chunk = the P2 cache).
Chunks c < 32 keep the P2 seed ([20261207, c], bit-identical to the existing cache); chunks c >= 32 are the P3 extension
(32000 new mixtures = chunks 32..159) and use the new seed [20261210, c]. Same mixture recipe for every chunk.
Run: python scripts/r2_post_data.py --stage mix --data-root DATA --ext-package PKG --mpsenet DIR --out DIR [--device cuda]
     python scripts/r2_post_data.py --stage zip --zip-model DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

L = 48000
Z11A = dict(weights="weights/gru_v8p2z11a.pt", level_norm=True, level_mode="rms_norm", target_rms=0.079130)
EXT_MIX = dict(p_libri=0.0, p_ext_noise=0.6, corpora=["demand", "esc50", "musan", "wham", "us8k", "fsd50k"],
               snr_db=[-5, 15], p_second=0.3, second_rel_db=[-10, 0], p_syn=0.15, p_shape=0.5)
REMIX = dict(peak=0.99, p_dm=0.0, p_speed=0.5, speed_range=[0.9, 1.1], p_eq=0.5, eq_low_hz=[150, 500],
             eq_high_hz=[2000, 5000], eq_gain_db=[-6, 6])
GAIN_DB = (-35.0, 5.0)
SEED = 20261207
SEED_P3 = 20261210  # exp/r2-p3 extension chunks (c >= P2_CHUNKS)
P2_CHUNKS = 32


def chunk_seed(c: int) -> list[int]:
    return [SEED if c < P2_CHUNKS else SEED_P3, c]


def chunk_range(a) -> range:
    if a.chunks:
        s, e = (int(v) for v in a.chunks.split(":"))
        if not 0 <= s < e:
            raise SystemExit(f"bad --chunks {a.chunks}")
        return range(s, e)
    return range(a.n // a.chunk)


def rms(x) -> float:
    return max(float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2))), 1e-6)


def check(name, y):
    y = np.asarray(y)
    if y.shape != (L,) or not np.all(np.isfinite(y)):
        raise RuntimeError(f"{name}: bad output shape {y.shape} or non-finite values")
    return y


def save_npz(path: Path, **arrs):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def load_mpsenet(repo: Path, device: str):
    import torch

    class AttrDict(dict):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.__dict__ = self
    import importlib.util
    import types
    # MP-SENet's models/model.py and utils.py import joblib / matplotlib for training-time metrics and plots only;
    # register inert stand-ins if they are not installed (nothing from them is called at inference)
    for mod in ("joblib", "matplotlib", "matplotlib.pylab"):
        if importlib.util.find_spec(mod.split(".")[0]) is None and mod not in sys.modules:
            m = types.ModuleType(mod)
            m.Parallel = m.delayed = None
            m.use = lambda *a, **k: None
            sys.modules[mod] = m
    if "matplotlib" in sys.modules and not hasattr(sys.modules["matplotlib"], "pylab"):
        sys.modules["matplotlib"].pylab = sys.modules.get("matplotlib.pylab")
    sys.path.insert(0, str(repo))
    from models.model import MPNet  # noqa: E402  (MP-SENet repo code, MIT)
    h = AttrDict(json.loads((repo / "best_ckpt" / "config.json").read_text()))
    model = MPNet(h).to(device)
    model.load_state_dict(torch.load(repo / "best_ckpt" / "g_best_dns", map_location=device, weights_only=True)["generator"])
    model.eval()
    win = torch.hann_window(h.win_size, device=device)

    @torch.inference_mode()
    def run(x16: np.ndarray) -> np.ndarray:  # = scripts/gen/ext_infer.py load_mpsenet (RMS norm to 1, undone)
        x = torch.from_numpy(x16.astype(np.float32)).to(device)
        norm = torch.sqrt(len(x) / torch.sum(x ** 2.0))
        s = torch.view_as_real(torch.stft((x * norm)[None], h.n_fft, hop_length=h.hop_size, win_length=h.win_size,
                                          window=win, center=True, pad_mode="reflect", normalized=False,
                                          return_complex=True))
        mag = torch.sqrt(s.pow(2).sum(-1) + 1e-9)
        pha = torch.atan2(s[..., 1] + 1e-10, s[..., 0] + 1e-5)
        amp_g, pha_g, _ = model(torch.pow(mag, h.compress_factor), pha)
        amp_g = torch.pow(amp_g, 1.0 / h.compress_factor)
        y = torch.istft(torch.complex(amp_g * torch.cos(pha_g), amp_g * torch.sin(pha_g)), h.n_fft,
                        hop_length=h.hop_size, win_length=h.win_size, window=win, center=True)
        y = (y / norm).squeeze().double().cpu().numpy()
        return np.pad(y, (0, max(0, L - len(y))))[:L]
    return run


def stage_mix(a):
    import pandas as pd  # noqa: F401
    import torch
    from nrc.data.remix import RemixData
    from nrc.io import load_manifest, resolve_data_root
    from nrc.methods import gru_mask
    root = resolve_data_root(a.data_root)
    mix = dict(EXT_MIX, package=a.ext_package)
    data = RemixData.from_manifest(root, load_manifest(root, "train"), None, ext_mix=mix, **REMIX)
    print(data.ext.summary(), flush=True)
    mp = load_mpsenet(Path(a.mpsenet), a.device)
    torch.manual_seed(0)
    for c in chunk_range(a):
        out = Path(a.out) / f"chunk_{c:03d}_mix.npz"
        if out.is_file():
            continue
        t0 = time.time()
        rng = np.random.default_rng(chunk_seed(c))
        A = {k: np.zeros((a.chunk, L), np.float16) for k in ("clean", "z11a", "mpdns")}
        A["noisy"] = np.zeros((a.chunk, L), np.int16)
        meta = np.zeros((a.chunk, 2), np.float32)
        for i in range(a.chunk):
            cl, mx = data.sample(rng)
            g = 10 ** (rng.uniform(*GAIN_DB) / 20)
            cl, mx = cl.astype(np.float64) * g, mx.astype(np.float64) * g
            pk = float(np.abs(mx).max())
            if pk > 0.99:
                cl, mx = cl * 0.99 / pk, mx * 0.99 / pk
            xi = np.clip(np.round(mx * 32768), -32768, 32767).astype(np.int16)
            xq = xi / 32768.0
            r = rms(xq)
            z = check("z11a", gru_mask.enhance(xq, 16000, device=a.device, **Z11A))
            m = check("mpdns", mp(xq))
            A["noisy"][i] = xi
            for k, v in (("clean", cl), ("z11a", z), ("mpdns", m)):
                A[k][i] = (v / r).astype(np.float16)
            meta[i] = (20 * np.log10(g), 20 * np.log10(r))
        if not all(np.all(np.isfinite(v)) for v in A.values()):
            raise RuntimeError(f"chunk {c}: float16 overflow / non-finite")
        save_npz(out, meta=meta, **A)
        print(f"chunk {c}: {a.chunk} mixtures in {time.time() - t0:.0f} s -> {out}", flush=True)


def zip_runner(model_dir):
    import contextlib
    import io
    import soundfile as sf
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    ans = pipeline(Tasks.acoustic_noise_suppression, model=str(Path(model_dir)))
    tmp = Path(tempfile.mkdtemp(prefix="zip_"))

    def run(xq: np.ndarray) -> np.ndarray:  # int16 in -> float out (pipeline level, as scripts/gen/ext_infer.py)
        sf.write(str(tmp / "in.wav"), xq, 16000, subtype="PCM_16")
        with contextlib.redirect_stdout(io.StringIO()):
            res = ans(str(tmp / "in.wav"), output_path=str(tmp / "out.wav"))
        y = np.frombuffer(res["output_pcm"], dtype=np.int16).astype(np.float64) / 32768.0
        return np.pad(y, (0, max(0, len(xq) - len(y))))[:len(xq)]
    return run


def compare(name, y, ref16):
    c = float(np.corrcoef(y, ref16.astype(np.float64))[0, 1])
    print(f"  {name}: corr with the cached local output {c:.5f}", flush=True)
    if not c >= 0.995:
        raise RuntimeError(f"{name}: output differs from the cached local output (corr {c:.4f} < 0.995)")


def stage_check(a):
    d = np.load(Path(a.dev) / "validation.npz")
    if a.stage == "check_mix":
        from nrc.methods import gru_mask
        mp = load_mpsenet(Path(a.mpsenet), a.device)
        for i in range(a.check_n):
            xq = d["noisy"][i].astype(np.float64) / 32768.0
            compare(f"z11a {d['names'][i]}", gru_mask.enhance(xq, 16000, device=a.device, **Z11A), d["z11a"][i])
            compare(f"mpdns {d['names'][i]}", mp(xq), d["mpdns"][i])
    else:
        run = zip_runner(a.zip_model)
        for i in range(a.check_n):
            compare(f"zip {d['names'][i]}", run(d["noisy"][i]), d["zip"][i])


def stage_zip(a):
    run = zip_runner(a.zip_model)
    for c in chunk_range(a):
        src, out = Path(a.out) / f"chunk_{c:03d}_mix.npz", Path(a.out) / f"chunk_{c:03d}_zip.npz"
        if out.is_file():
            continue
        if not src.is_file():
            raise FileNotFoundError(f"{src}: run --stage mix first")
        t0 = time.time()
        d = np.load(src)
        Z = np.zeros(d["noisy"].shape, np.float16)
        for i in range(len(Z)):
            xq = d["noisy"][i]
            y = check("zip", run(xq))
            Z[i] = (y / rms(xq / 32768.0)).astype(np.float16)
        save_npz(out, zip=Z)
        print(f"chunk {c}: zip in {time.time() - t0:.0f} s -> {out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("mix", "zip", "check_mix", "check_zip"))
    ap.add_argument("--dev", default=None, help="nrc_post/dev (check stages)")
    ap.add_argument("--check-n", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--chunks", default=None, help="START:END chunk indices (exp/r2-p3: 32:160); default 0:n/chunk")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ext-package", default=str(REPO / "data_ext" / "pkg" / "nrc_ext_z10"))
    ap.add_argument("--mpsenet", default=None, help="dir with models/ and best_ckpt/{config.json,g_best_dns}")
    ap.add_argument("--zip-model", default=None, help="ModelScope model dir speech_zipenhancer_ans_multiloss_16k_base")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.n % a.chunk:
        raise SystemExit("--n must be a multiple of --chunk")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)  # gru_mask weights path is repo-relative
    if a.stage.startswith("check"):
        stage_check(a)
        print(f"stage {a.stage}: OK")
        return 0
    (stage_mix if a.stage == "mix" else stage_zip)(a)
    print(f"stage {a.stage}: chunks {chunk_range(a).start}..{chunk_range(a).stop - 1} present in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
