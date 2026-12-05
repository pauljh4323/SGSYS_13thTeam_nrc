"""Zero-shot inference with a public pretrained enhancer (exp/r2-gen; reference only, never part of main.py).

Runs inside the model's own conda env (ext_dfn / ext_mpsenet / ext_cmgan; not in requirements*.txt) and is
self-contained (no nrc import). For every file of a split it writes outputs/ext_<model>/<split>/<noisy name>
(16-bit PCM, 16 kHz, same length: shorter/longer model outputs are zero-padded/cropped and counted) and
outputs/ext_<model>/<split>_timing.csv (model CPU seconds per file, torch threads). Existing outputs are
skipped (resumable). A file whose output would clip in 16-bit is scaled as a whole to peak 0.99 (PESQ is
level-invariant), counted as rescaled_files in <split>_meta.json. Score with eval.py --config configs/gen/ext_<model>.yaml --pred-dir ...

  dfn3     DeepFilterNet3 (pip deepfilternet 0.5.6, default model): 16 kHz -> 48 kHz resample_poly(3, 1),
           df.enhance.enhance, -> 16 kHz resample_poly(1, 3).
  mpsenet  MP-SENet official best_ckpt/g_best_vb (VoiceBank+DEMAND), steps of the repo's inference.py
           (RMS normalisation, compressed mag/phase STFT 400/100/400, inverse, de-normalisation).
  cmgan    CMGAN official src/best_ckpt/ckpt (VoiceBank+DEMAND), steps of src/evaluation.py
           enhance_one_track on CPU (torch.stft return_complex + view_as_real: same numbers as the old API).
  mossformergan  ClearerVoice-Studio MossFormerGAN_SE_16K (exp/r2-ideas A0), the README demo path unchanged:
           ClearVoice(task='speech_enhancement', model_names=['MossFormerGAN_SE_16K']) on the noisy wav file,
           then ClearVoice.write (float * 32768 -> astype(int16), no clip, no rescale), i.e. what a team running
           the demo zero-shot would submit. Checkpoint from huggingface alibabasglab/MossFormerGAN_SE_16K into
           <repo>/checkpoints (the package resolves it relative to its cwd).
  frcrn    ClearerVoice-Studio FRCRN_SE_16K (exp/r2-combo C4), same demo path as mossformergan (huggingface
           alibabasglab/FRCRN_SE_16K).
  mpsenet_dns  MP-SENet official best_ckpt/g_best_dns (DNS Challenge data), otherwise identical to mpsenet.
  zipenhancer  ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base (exp/r2-combo C4), own env ext_zip; model
           forward on the RMS-free float waveform via the ModelScope pipeline's model (see load_zipenhancer).
--input-dir DIR: read the input wav from DIR/<noisy name> instead of the split's noisy file (cascade other(ours(x)),
  level probe inputs); --tag NAME: write to outputs/ext_<model>/NAME instead of outputs/ext_<model>/<split>.
Run: python scripts/gen/ext_infer.py --model <m> --split <split> [--repo data_ext/repos/<repo>] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[2]
REPOS = {"mpsenet": REPO / "data_ext" / "repos" / "MP-SENet", "cmgan": REPO / "data_ext" / "repos" / "CMGAN" / "src",
         "mossformergan": REPO / "data_ext" / "repos" / "ClearerVoice-Studio" / "clearvoice"}
REPOS["frcrn"] = REPOS["mossformergan"]
REPOS["mpsenet_dns"] = REPOS["mpsenet"]
CV_NAMES = {"mossformergan": "MossFormerGAN_SE_16K", "frcrn": "FRCRN_SE_16K"}


def split_files(split: str) -> tuple[Path, pd.DataFrame]:
    if split in ("train", "validation"):
        root = REPO / "data" / "noise_reduction_challenge"
        return root, pd.read_csv(root / split / "samples.csv", encoding="utf-8-sig")
    root = REPO / "data" / ("val_remix" if split == "val_remix" else f"gen/{split}")
    return root, pd.read_csv(root / "samples.csv", encoding="utf-8-sig")


class AttrDict(dict):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.__dict__ = self


def load_dfn3():
    from df.enhance import enhance, init_df
    model, df_state, _ = init_df()  # default = DeepFilterNet3 checkpoint
    model.eval()

    def run(x16: np.ndarray) -> np.ndarray:
        x48 = torch.from_numpy(resample_poly(x16, 3, 1).astype(np.float32)).unsqueeze(0)
        y48 = enhance(model, df_state, x48).squeeze(0).numpy().astype(np.float64)
        return resample_poly(y48, 1, 3)
    return model, run, {"checkpoint": "DeepFilterNet3 (deepfilternet 0.5.6 default)", "sr_model": 48000}


def load_mpsenet(repo: Path, ckpt_name: str = "g_best_vb"):
    sys.path.insert(0, str(repo))
    from models.model import MPNet  # noqa: E402  (repo code)
    ckpt = repo / "best_ckpt" / ckpt_name
    h = AttrDict(json.loads((repo / "best_ckpt" / "config.json").read_text()))
    model = MPNet(h)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["generator"])
    model.eval()
    win = torch.hann_window(h.win_size)

    def stft(y):
        s = torch.view_as_real(torch.stft(y, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=win,
                                          center=True, pad_mode="reflect", normalized=False, return_complex=True))
        mag = torch.sqrt(s.pow(2).sum(-1) + 1e-9)
        pha = torch.atan2(s[..., 1] + 1e-10, s[..., 0] + 1e-5)
        return torch.pow(mag, h.compress_factor), pha

    def istft(mag, pha):
        mag = torch.pow(mag, 1.0 / h.compress_factor)
        com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
        return torch.istft(com, h.n_fft, hop_length=h.hop_size, win_length=h.win_size, window=win, center=True)

    def run(x16: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(x16.astype(np.float32))
        norm = torch.sqrt(len(x) / torch.sum(x ** 2.0))
        amp, pha = stft((x * norm).unsqueeze(0))
        amp_g, pha_g, _ = model(amp, pha)
        return (istft(amp_g, pha_g) / norm).squeeze().numpy().astype(np.float64)
    return model, run, {"checkpoint": str(ckpt.relative_to(REPO).as_posix()), "sr_model": 16000}


def load_cmgan(repo: Path):
    sys.path.insert(0, str(repo))
    from models import generator  # noqa: E402  (repo code)
    from utils import power_compress, power_uncompress  # noqa: E402
    ckpt = repo / "best_ckpt" / "ckpt"
    n_fft, hop, cut_len = 400, 100, 16000 * 16
    model = generator.TSCNet(num_channel=64, num_features=n_fft // 2 + 1)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    win = torch.hamming_window(n_fft)

    def run(x16: np.ndarray) -> np.ndarray:
        noisy = torch.from_numpy(x16.astype(np.float32)).unsqueeze(0)
        c = torch.sqrt(noisy.size(-1) / torch.sum(noisy ** 2.0, dim=-1))
        noisy = torch.transpose(torch.transpose(noisy, 0, 1) * c, 0, 1)
        length = noisy.size(-1)
        frame_num = int(np.ceil(length / 100))
        padded_len = frame_num * 100
        noisy = torch.cat([noisy, noisy[:, :padded_len - length]], dim=-1)
        if padded_len > cut_len:
            bs = int(np.ceil(padded_len / cut_len))
            while 100 % bs != 0:
                bs += 1
            noisy = torch.reshape(noisy, (bs, -1))
        spec = torch.view_as_real(torch.stft(noisy, n_fft, hop, window=win, onesided=True, return_complex=True))
        spec = power_compress(spec).permute(0, 1, 3, 2)
        er, ei = model(spec)
        er, ei = er.permute(0, 1, 3, 2), ei.permute(0, 1, 3, 2)
        unc = power_uncompress(er, ei).squeeze(1)
        y = torch.istft(torch.view_as_complex(unc.contiguous()), n_fft, hop, window=win, onesided=True)
        return (torch.flatten(y / c)[:length]).numpy().astype(np.float64)
    return model, run, {"checkpoint": str(ckpt.relative_to(REPO).as_posix()), "sr_model": 16000}


def load_mossformergan(repo: Path, name: str = "MossFormerGAN_SE_16K"):
    import os
    os.chdir(repo)  # checkpoint_dir "checkpoints/<name>" is relative to the cwd
    sys.path.insert(0, str(repo))
    from clearvoice import ClearVoice  # noqa: E402  (repo code)
    cv = ClearVoice(task="speech_enhancement", model_names=[name])
    m = cv.models[0]
    info = {"checkpoint": f"huggingface alibabasglab/{name} -> "
                          + (Path(m.args.checkpoint_dir) / open(Path(m.args.checkpoint_dir) / "last_best_checkpoint")
                             .readline().strip()).as_posix(),
            "sr_model": 16000, "write": "ClearVoice.write (float*32768 astype int16, no clip)",
            "one_time_decode_length": m.args.one_time_decode_length, "decode_window": m.args.decode_window}

    def run_file(src: Path, dst: Path) -> np.ndarray:
        y = cv(input_path=str(src), online_write=False)  # (1, T) float, scaled back by the reader's scalar
        cv.write(y, output_path=str(dst))
        return np.asarray(y, dtype=np.float64).reshape(-1)
    return m.model, run_file, info


def load_zipenhancer():
    """ModelScope pipeline as published (Apache-2.0): audio_norm of the input to -25 dB, one pass for <= 10 s, output
    written by the pipeline's postprocess (float * 32768 astype int16) at the normalised level (not scaled back)."""
    import contextlib
    import io
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    mdir = REPO / "data_ext" / "models" / "zipenhancer" / "iic" / "speech_zipenhancer_ans_multiloss_16k_base"
    ans = pipeline(Tasks.acoustic_noise_suppression, model=str(mdir))
    info = {"checkpoint": "modelscope iic/speech_zipenhancer_ans_multiloss_16k_base pytorch_model.bin",
            "sr_model": 16000, "write": "pipeline postprocess (float*32768 astype int16, no clip, input level not restored)"}

    def run_file(src: Path, dst: Path) -> np.ndarray:
        with contextlib.redirect_stdout(io.StringIO()):  # the pipeline prints shapes per call
            res = ans(str(src), output_path=str(dst))
        return np.frombuffer(res["output_pcm"], dtype=np.int16).astype(np.float64) / 32768.0
    return ans.model, run_file, info


def free_mb() -> int:
    """Free physical memory in MB (Windows GlobalMemoryStatusEx; elsewhere /proc/meminfo MemAvailable)."""
    if sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("tot", "avail", "totpf", "availpf", "totv", "availv", "ext")]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.avail // 2**20)
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024
    return 1 << 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True,
                    choices=("dfn3", "mpsenet", "mpsenet_dns", "cmgan", "mossformergan", "frcrn", "zipenhancer"))
    ap.add_argument("--input-dir", default=None, help="read inputs from DIR/<noisy name> (cascade, probe)")
    ap.add_argument("--tag", default=None, help="output folder name under outputs/ext_<model>/ (default: split)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=0, help="stop after this many new files (0 = all); rerun resumes")
    ap.add_argument("--mem-every", type=int, default=20, help="check free memory every N new files")
    ap.add_argument("--min-free-mb", type=int, default=1536, help="stop cleanly (exit 3) below this free memory")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    run_file = None
    if args.model == "dfn3":
        model, run, info = load_dfn3()
    elif args.model in CV_NAMES:
        repo = Path(args.repo) if args.repo else REPOS[args.model]
        model, run_file, info = load_mossformergan(repo.resolve(), CV_NAMES[args.model])
    elif args.model == "zipenhancer":
        model, run_file, info = load_zipenhancer()
    elif args.model in ("mpsenet", "mpsenet_dns"):
        repo = Path(args.repo) if args.repo else REPOS[args.model]
        model, run, info = load_mpsenet(repo.resolve(), "g_best_dns" if args.model == "mpsenet_dns" else "g_best_vb")
    else:
        repo = Path(args.repo) if args.repo else REPOS[args.model]
        model, run, info = load_cmgan(repo.resolve())
    n_params = sum(p.numel() for p in model.parameters())
    root, man = split_files(args.split)
    out_root = REPO / "outputs" / f"ext_{args.model}"
    tag = args.tag or args.split
    in_dir = Path(args.input_dir).resolve() if args.input_dir else None
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    tpath = out_root / f"{tag}_timing.csv"
    timing = pd.read_csv(tpath).to_dict("records") if tpath.is_file() else []
    # A row written before peak rescaling existed (no "rescaled" field) that clipped was hard-clipped: redo it.
    seen = {r["file"] for r in timing if not (pd.isna(r.get("rescaled", np.nan)) and r.get("clipped", 0) > 0)}
    n_new = 0
    for _, r in man.iterrows():
        name = Path(r.noisy_path).name
        dst = out / name
        if dst.is_file() and name in seen:
            continue
        if args.max_files and n_new >= args.max_files:
            print(f"stop: --max-files {args.max_files} reached ({len(timing)} files done)"); return 0
        if n_new % args.mem_every == 0 and (fm := free_mb()) < args.min_free_mb:
            print(f"STOP: free memory {fm} MB < {args.min_free_mb} MB after {n_new} new files"); return 3
        n_new += 1
        src = in_dir / name if in_dir else root / r.noisy_path
        x, sr = sf.read(str(src), dtype="float64")
        assert sr == 16000 and x.ndim == 1
        t0 = time.process_time(); w0 = time.perf_counter()
        if run_file is not None:  # the package writes the file itself (its own int16 conversion)
            with torch.inference_mode():
                y = run_file(src.resolve(), dst)
            cpu, wall = time.process_time() - t0, time.perf_counter() - w0
            info_w = sf.info(str(dst))
            assert info_w.samplerate == 16000 and info_w.channels == 1 and info_w.frames == x.size, info_w
            assert info_w.subtype == "PCM_16", info_w.subtype
            over = int(np.count_nonzero((y * 32768.0 > 32767) | (y * 32768.0 < -32768)))  # wrapped by astype
            timing = [t for t in timing if t["file"] != name] + [
                {"file": name, "seconds_audio": x.size / 16000, "cpu_s": cpu, "wall_s": wall,
                 "len_diff": int(y.size - x.size), "clipped": over, "rescaled": 0,
                 "peak": float(np.max(np.abs(y))) if y.size else 0.0}]
            pd.DataFrame(timing).to_csv(tpath, index=False)
            continue
        with torch.inference_mode():
            y = run(x)
        cpu, wall = time.process_time() - t0, time.perf_counter() - w0
        len_diff = int(y.size - x.size)
        y = y[:x.size] if y.size >= x.size else np.pad(y, (0, x.size - y.size))
        if not np.isfinite(y).all():
            y = np.nan_to_num(y)
        scaled = np.round(y * 32768.0)
        clipped = int(np.count_nonzero((scaled > 32767) | (scaled < -32768)))  # would-clip samples before rescale
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        rescaled = int(clipped > 0)
        if rescaled:  # PESQ is level-invariant: scale the whole file to peak 0.99 instead of hard-clipping
            scaled = np.round(y * (0.99 / peak) * 32768.0)
        sf.write(str(dst), np.clip(scaled, -32768, 32767).astype(np.int16), 16000, subtype="PCM_16")
        timing = [t for t in timing if t["file"] != name] + [
            {"file": name, "seconds_audio": x.size / 16000, "cpu_s": cpu, "wall_s": wall, "len_diff": len_diff,
             "clipped": clipped, "rescaled": rescaled, "peak": peak}]
        pd.DataFrame(timing).to_csv(tpath, index=False)
    t = pd.DataFrame(timing)
    meta = {"model": args.model, "input_dir": str(in_dir) if in_dir else None, "params": n_params, "threads": torch.get_num_threads(), "torch": torch.__version__,
            **info, "files": len(t), "cpu_s_per_file_mean": float(t.cpu_s.mean()),
            "wall_s_per_file_mean": float(t.wall_s.mean()), "len_mismatch_files": int((t.len_diff != 0).sum()),
            "clipped_samples": int(t.clipped.sum()),
            "rescaled_files": int(t["rescaled"].fillna(0).sum()) if "rescaled" in t else 0}
    (out_root / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
