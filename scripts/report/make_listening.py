"""Listening pack for the final report -> listening/r2/ (git-ignored; audio is never committed).

    conda run -n nrc python scripts/report/make_listening.py [--perfile-dirs outputs ../OPR_HR_aug/outputs]

8 conditions x {noisy, gru_v5b, gru_v8p2zw80, gru_v8p2z11a, clean} as 16-bit WAV, plus listening/r2/index.md with
blank note lines for the team. Enhancement uses the inference configs unchanged (configs/dl/*.yaml through
nrc.methods.get_method, the same path as main.py / eval.py). PESQ values in the index are copied from the eval.py
per-file CSVs where they exist; nothing is scored here.

Selection rule (fixed before listening): four files are the ones already shown in docs/figures/r2_final (median-PESQ
file of their category for z10a, see its README); the other four are the median-z11a-PESQ file of their group.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _sources import REPO, find_perfile, manifest  # noqa: E402

OUT = REPO / "listening/r2"
MODELS = [("v5b", "gru_v5b_off"), ("zw80", "gru_v8p2zw80"), ("z11a", "gru_v8p2z11a")]

# (key, Korean condition, split, fixed segment_id or a selector over the z11a per-file CSV)
CONDITIONS = [
    ("babble", "babble (WHAM! 카페 babble, 0 dB)", "gen_unseen2_test", "speaker015_utt01_seg0011_gu21"),
    ("cafe", "카페·식당 (CochlScene Cafe/Restaurant)", "gen_unseen3_test",
     lambda d: d[d["noise_category"].isin(["Cafe", "Restaurant"])]),
    ("broadband", "광대역 정상 잡음 (NOISEX-92 broadband, 5 dB)", "validation", "speaker040_utt01_seg0018"),
    ("tonal", "음조성 잡음 (UrbanSound8K siren, 0 dB)", "gen_unseen2_test", "speaker015_utt01_seg0007_gu20"),
    ("impulsive", "충격성 잡음 (ESC-50 can_opening, 5 dB)", "gen_unseen_test", "speaker016_utt01_seg0018_gu0"),
    ("snr-5", "입력 SNR -5 dB (unseen 잡음)", "gen_unseen_test", lambda d: d[d["target_snr_db"] == -5]),
    ("snr0", "입력 SNR 0 dB (validation)", "validation", lambda d: d[d["target_snr_db"] == 0]),
    ("snr10", "입력 SNR 10 dB (validation)", "validation", lambda d: d[d["target_snr_db"] == 10]),
]


def data_dir(split: str) -> Path:
    return REPO / ("data/noise_reduction_challenge" if split == "validation" else f"data/gen/{split}")


def median_row(d: pd.DataFrame) -> str:
    d = d.sort_values(["pesq", "segment_id"]).reset_index(drop=True)
    return d.loc[(len(d) - 1) // 2, "segment_id"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perfile-dirs", nargs="*", default=["outputs", "../OPR_HR_aug/outputs"])
    args = ap.parse_args(argv)
    dirs = [(REPO / d).resolve() for d in args.perfile_dirs]

    from _common import load_config  # scripts/_common.py (same config loader as eval.py)
    from nrc.io import write_wav_pcm16
    from nrc.methods import get_method

    methods = {}
    for short, cfg_name in MODELS:
        cfg = load_config(REPO / f"configs/dl/{cfg_name}.yaml")
        methods[short] = get_method(cfg["method"], **cfg["params"])

    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# 2차 청취 자료 (git 미포함)", "",
             "생성: `conda run -n nrc python scripts/report/make_listening.py`. 각 조건마다 noisy / gru_v5b / "
             "gru_v8p2zw80 / gru_v8p2z11a / clean 16-bit WAV.",
             "선택 규칙 (청취 전에 고정): babble·broadband·tonal·impulsive는 docs/figures/r2_final 그림과 같은 파일, "
             "나머지는 그 묶음에서 z11a PESQ 중앙값 파일.",
             "PESQ는 eval.py 파일별 CSV 값 (없으면 —). 2차 모델 출력은 rms_norm 레벨이므로 noisy·clean과 음량이 다를 수 있음.", ""]
    for i, (key, cond, split, sel) in enumerate(CONDITIONS, 1):
        man = pd.read_csv(manifest(split), encoding="utf-8-sig")
        z11 = pd.read_csv(find_perfile("gru_v8p2z11a", split, dirs))
        seg = sel if isinstance(sel, str) else median_row(sel(z11))
        row = man.set_index("segment_id").loc[seg]
        base = data_dir(split)
        noisy, sr = sf.read(base / row["noisy_path"], dtype="float32")
        clean, _ = sf.read(base / row["clean_path"], dtype="float32")
        stem = f"{i:02d}_{key}"
        names = {"noisy": f"{stem}_noisy.wav", "clean": f"{stem}_clean.wav"}
        write_wav_pcm16(OUT / names["noisy"], noisy, sr)
        write_wav_pcm16(OUT / names["clean"], clean, sr)
        pesq = {}
        for short, cfg_name in MODELS:
            y = methods[short](noisy, sr)
            names[short] = f"{stem}_{short}.wav"
            write_wav_pcm16(OUT / names[short], y, sr)
            p = find_perfile(cfg_name, split, dirs)
            v = None
            if p is not None:
                d = pd.read_csv(p).set_index("segment_id")
                if seg in d.index:
                    v = d.loc[seg, "pesq"]
                    pesq["noisy"] = v - d.loc[seg, "delta_pesq"]
            pesq[short] = v
        f = lambda k: "—" if pesq.get(k) is None else f"{pesq[k]:.2f}"  # noqa: E731
        lines += [f"## {i}. {cond}", "",
                  f"- 파일: `{split}` `{seg}` (잡음 {row['noise_collection']} / {row['noise_category']}, "
                  f"목표 SNR {row['target_snr_db']:g} dB)",
                  f"- WAV: {', '.join(names[k] for k in ('noisy', 'v5b', 'zw80', 'z11a', 'clean'))}",
                  f"- PESQ: noisy {f('noisy')} / v5b {f('v5b')} / zw80 {f('zw80')} / z11a {f('z11a')}",
                  "- 메모 — 아티팩트 (음악성 잡음, 선 성분 등): ", "- 메모 — 음성 왜곡: ", "- 메모 — 잔여 잡음: ", ""]
        print(f"{stem}: {split} {seg}")
    (OUT / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('*.wav')))} wav + index.md to {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
