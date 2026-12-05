"""exp/r2-combo: combine gru_v8p2z11a (ours) with a public pretrained 16 kHz SE model, from cached 16-bit WAVs.

No training, no scoring here: every combination writes 16-bit WAVs to outputs/<cfg>/<split>/<noisy name> and a placeholder
config configs/combo/<cfg>.yaml; metrics come only from
  python scripts/eval.py --config configs/combo/<cfg>.yaml --split <split> --pred-dir outputs/<cfg>/<split> --jobs 1
Rule: CLAUDE.md "Round-2 combo rule" (committed before any combo result). Selection on gen_unseen3_dev only.

Inputs (both 16-bit, same length as the noisy file):
  y = ours:  outputs/gru_v8p2z11a/<split>/noisy/<name>      (scripts/enhance.py, = what main.py writes)
  o = other: outputs/ext_<model>/<tag>/<name>               (scripts/gen/ext_infer.py)
LS gain: o' = a o with a = <o, y> / <o, o> (the other model's output matched to ours in level and sign).
Families
  A1  waveform mix        w y + (1 - w) o',                 w in 0.5 .. 0.9 step 0.1
  A2  band blend          STFT (Hann 512 / hop 128): per-band weight of ours (<1 kHz, 1-4 kHz, >4 kHz) in {0.5, 0.7, 0.9},
                          W Y + (1 - W) O', 27 configs
  A3  phase borrowing     |Y| exp(j angle O')  (same STFT)
  C1  cascade             other(ours(x)): ext_infer.py --input-dir outputs/gru_v8p2z11a/<split>/noisy (tag <split>_on_z11a);
                          ours(other(x)): z11a (configs/dl/gru_v8p2z11a.yaml, rms_norm) on o, here (`cascade`)
Every output is peak-guarded to 0.99 (whole-file scale, PESQ is level-invariant) and written as 16-bit PCM.

Commands (repo root, env nrc):
  python scripts/gen/r2_combo.py grid    --model mgan --split gen_unseen3_dev [--only cfg1,cfg2]
  python scripts/gen/r2_combo.py grid    --model z12a --split gen_unseen3_dev --only cmb_z12a_a1_w05,...  (z12 step, A1)
  python scripts/gen/r2_combo.py cascade --model mgan --split gen_unseen3_dev       (ours(other(x)))
  python scripts/gen/r2_combo.py c1o     --model mgan --split gen_unseen3_dev       (config + copy of other(ours(x)))
  python scripts/gen/r2_combo.py probe-inputs [--gains -30 -20 -10 0]              (gain-scaled validation inputs + z11a)
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from _common import load_config  # noqa: E402

from nrc.io import load_manifest, read_row, resolve_data_root, split_root  # noqa: E402

MODELS = {"mgan": "ext_mossformergan", "mpdns": "ext_mpsenet_dns", "zip": "ext_zipenhancer", "frcrn": "ext_frcrn",
          # z12 siblings (scripts/enhance.py outputs, outputs/<cfg>/<split>/noisy/<name>): z12 combo step, A1 only
          "z12a": "gru_v8p2z12a", "z12b": "gru_v8p2z12b", "z12b_swa": "gru_v8p2z12b_swa"}
BASE = "gru_v8p2z11a"
NFFT, HOP, SR = 512, 128, 16000
A1_W = (0.5, 0.6, 0.7, 0.8, 0.9)
A2_W = (0.5, 0.7, 0.9)
EDGES_HZ = (1000.0, 4000.0)


def names(split: str) -> list[str]:
    return [Path(p).name for p in load_manifest(resolve_data_root(None), split).noisy_path]


def ours_dir(split: str, gain=None) -> Path:
    return REPO / "outputs" / (BASE if gain is None else f"{BASE}_gain{gain:g}dB") / split / "noisy"


def other_dir(model: str, tag: str) -> Path:
    return REPO / "outputs" / MODELS[model] / tag


def read16(p: Path) -> np.ndarray:
    x, sr = sf.read(str(p), dtype="float64")
    assert sr == SR and x.ndim == 1, p
    return x


def write16(p: Path, y: np.ndarray) -> int:
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    scaled = pk > 0.99
    if scaled:
        y = y * (0.99 / pk)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), np.clip(np.round(y * 32768.0), -32768, 32767).astype(np.int16), SR, subtype="PCM_16")
    return int(scaled)


def ls_match(o: np.ndarray, y: np.ndarray) -> np.ndarray:
    den = float(np.dot(o, o))
    return o * (float(np.dot(o, y)) / den) if den > 0 else o


def spec(x):
    return stft(x, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="zeros", padded=True)[2]


def ispec(X, n):
    y = istft(X, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)[1]
    return y[:n] if y.size >= n else np.pad(y, (0, n - y.size))


def band_w(wl, wm, wh) -> np.ndarray:
    f = np.arange(NFFT // 2 + 1) * SR / NFFT
    return np.where(f < EDGES_HZ[0], wl, np.where(f < EDGES_HZ[1], wm, wh))[:, None]


def grid_cfgs(model: str) -> dict:
    """cfg name -> (family, params)."""
    out = {f"cmb_{model}_a1_w{int(w * 10):02d}": ("A1", w) for w in A1_W}
    for wl in A2_W:
        for wm in A2_W:
            for wh in A2_W:
                out[f"cmb_{model}_a2_{int(wl * 10)}{int(wm * 10)}{int(wh * 10)}"] = ("A2", (wl, wm, wh))
    out[f"cmb_{model}_a3"] = ("A3", None)
    return out


def write_cfg(cfg: str, desc: str) -> None:
    p = REPO / "configs" / "combo" / f"{cfg}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file():
        p.write_text(f"# exp/r2-combo (scripts/gen/r2_combo.py): {desc}\n# Scored only with eval.py --pred-dir "
                     f"outputs/{cfg}/<split>; placeholder method.\nmethod: noisy\nparams: {{}}\n", encoding="utf-8")


def combine(fam, par, y, o):
    if fam == "A1":
        return par * y + (1 - par) * ls_match(o, y)
    Y, O = spec(y), spec(ls_match(o, y))
    if fam == "A2":
        W = band_w(*par)
        return ispec(W * Y + (1 - W) * O, y.size)
    if fam == "A3":
        return ispec(np.abs(Y) * np.exp(1j * np.angle(O)), y.size)
    raise ValueError(fam)


def cmd_grid(a) -> None:
    cfgs = grid_cfgs(a.model)
    if a.only:
        cfgs = {k: cfgs[k] for k in a.only.split(",")}
    tag = a.split if a.gain is None else f"probe_gain{a.gain:g}dB"
    if a.model.startswith("z12"):
        tag = f"{a.split}/noisy" if a.gain is None else f"{a.split}_gain{a.gain:g}dB/noisy"
    od = other_dir(a.model, tag)
    for cfg, (fam, par) in cfgs.items():
        write_cfg(cfg, f"{fam} {par} of {BASE} (ours) and {MODELS[a.model]} (LS-gain matched to ours)")
    n_scaled = dict.fromkeys(cfgs, 0)
    for nm in names(a.split):
        y, o = read16(ours_dir(a.split, a.gain) / nm), read16(od / nm)
        assert y.size == o.size, nm
        for cfg, (fam, par) in cfgs.items():
            out = REPO / "outputs" / cfg / (a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB") / nm
            n_scaled[cfg] += write16(out, combine(fam, par, y, o))
    print(f"{a.model} {tag}: {len(cfgs)} configs written; peak-guarded files: "
          + ", ".join(f"{k} {v}" for k, v in n_scaled.items() if v))


def cmd_cascade(a) -> None:
    """ours(other(x)): z11a on the other model's output."""
    from nrc.methods import get_method
    cfgd = load_config(REPO / "configs" / "dl" / f"{BASE}.yaml")
    meth = get_method(cfgd["method"], **cfgd["params"])
    cfg = f"cmb_{a.model}_c1_zo"
    write_cfg(cfg, f"C1 cascade ours(other(x)): {BASE} (rms_norm) on {MODELS[a.model]} outputs")
    tag = a.split if a.gain is None else f"probe_gain{a.gain:g}dB"
    sub = a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB"
    n = 0
    for nm in names(a.split):
        o = read16(other_dir(a.model, tag) / nm)
        n += write16(REPO / "outputs" / cfg / sub / nm, meth(o, SR))
    print(f"{cfg} {sub}: written; peak-guarded files {n}")


def cmd_c1o(a) -> None:
    """other(ours(x)): copy ext_infer's outputs on z11a inputs into outputs/<cfg>/<split> (16-bit as written)."""
    cfg = f"cmb_{a.model}_c1_oz"
    write_cfg(cfg, f"C1 cascade other(ours(x)): {MODELS[a.model]} on {BASE} outputs (ext_infer.py --input-dir)")
    tag = f"{a.split}_on_z11a" if a.gain is None else f"probe_gain{a.gain:g}dB_on_z11a"
    sub = a.split if a.gain is None else f"{a.split}_gain{a.gain:g}dB"
    dst = REPO / "outputs" / cfg / sub
    dst.mkdir(parents=True, exist_ok=True)
    for nm in names(a.split):
        shutil.copyfile(other_dir(a.model, tag) / nm, dst / nm)
    print(f"{cfg} {sub}: copied")


def cmd_probe_inputs(a) -> None:
    """Level probe: validation noisy x 10^(g/20) as float32 WAV (no quantisation) -> outputs/combo_probe_in/gain<g>dB/,
    and z11a on the same float input (16-bit) -> outputs/gru_v8p2z11a_gain<g>dB/validation/noisy/."""
    from nrc.io import write_wav_pcm16
    from nrc.methods import get_method
    cfgd = load_config(REPO / "configs" / "dl" / f"{BASE}.yaml")
    meth = get_method(cfgd["method"], **cfgd["params"])
    root = resolve_data_root(None)
    man = load_manifest(root, "validation")
    sroot = split_root(root, "validation")
    for g in a.gains:
        din = REPO / "outputs" / "combo_probe_in" / f"gain{g:g}dB"
        din.mkdir(parents=True, exist_ok=True)
        for _, r in man.iterrows():
            nm = Path(r.noisy_path).name
            x = read_row(sroot, r, "noisy") * 10.0 ** (g / 20.0)
            sf.write(str(din / nm), x.astype(np.float32), SR, subtype="FLOAT")
            write_wav_pcm16(ours_dir("validation", g) / nm, meth(x, SR))
        print(f"probe inputs gain {g:g} dB: {len(man)} files")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("grid", "cascade", "c1o"):
        p = sp.add_parser(c)
        p.add_argument("--model", required=True, choices=list(MODELS))
        p.add_argument("--split", required=True)
        p.add_argument("--gain", type=float, default=None, help="level probe (validation): use the gain-g inputs")
        if c == "grid":
            p.add_argument("--only", default="")
    p = sp.add_parser("probe-inputs")
    p.add_argument("--gains", type=float, nargs="+", default=[-30, -20, -10, 0])
    a = ap.parse_args(argv)
    {"grid": cmd_grid, "cascade": cmd_cascade, "c1o": cmd_c1o, "probe-inputs": cmd_probe_inputs}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
