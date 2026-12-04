"""Final-report assets (tables T1-T4, figures F1-F6) -> docs/final_report/assets/.

    conda run -n nrc python scripts/report/make_assets.py [--refs exp/r2-final ...] [--perfile-dirs outputs ../OPR_HR_aug/outputs]

Rerunnable: every number is read from results/experiments.csv (clean-hash rows only, union over --refs and the working
tree), the docs and the train logs; nothing is typed in except the TA example model (course notice) and the short
Korean descriptions of each step. Candidates that have no rows yet (gru_v8p2z12a / z12b) are skipped and appear
automatically once their rows exist. Light CPU only: no audio is processed (F2 reads parameter shapes from the
checkpoint with torch.load(weights_only=True)).
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sources import (DEFAULT_REFS, REPO, Results, find_perfile, git_show, hidden_scores,  # noqa: E402
                      manifest, read_text)

OUT = REPO / "docs/final_report/assets"
NA = "—"

# Colour-blind-safe categorical slots (dataviz reference palette, light mode; slots 1-3 validate all-pairs).
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

# Course notice (TA example model) and the inputs of T1 that are not eval.py rows of our own.
TA_EXAMPLE = {"pesq": 1.6922, "snr": 13.06}

# ------------------------------------------------------------------------------------------------- model registry
# (label, eval config) for T1. Rows without results are skipped (z12 candidates appear when their rows land).
T1_MODELS = [
    ("잡음 입력 (noisy)", "noisy"),
    ("조교 예시 모델", None),
    ("1차 제출 dsp-v7", "dsp_k"),
    ("gru_v5b (2차 시작점)", "gru_v5b_off"),
    ("gru_v8p2zw80 (sub-20261129)", "gru_v8p2zw80"),
    ("gru_v8p2z11a (sub-20261203)", "gru_v8p2z11a"),
    ("gru_v8p2z12a (후보)", "gru_v8p2z12a"),
    ("gru_v8p2z12b (후보)", "gru_v8p2z12b"),
]

# Promoted round-2 lineage (r2-prep merges, docs/submissions.md). Append later promotions here.
LINEAGE = [
    ("v5b", "gru_v5b", "gru_v5b_off", "출발점: Conv2d+BiGRU H256 크기 마스크, 회귀 손실 (cmag+MR-STFT+SI-SDR)"),
    ("v8p2", "gru_v8p2", "gru_v8p2", "미분 가능한 PESQ 손실 (torch-pesq) 미세조정"),
    ("v8p2x", "gru_v8p2x", "gru_v8p2x_rmsn", "v8p2 연장 학습 (Adam 재시작) + 추론 rms_norm"),
    ("v8p2y", "gru_v8p2y", "gru_v8p2y_rmsn", "입력 이득 U[-40,+6] dB 증강"),
    ("z2", "gru_v8p2z2", "gru_v8p2z2", "학습 시 rms_norm + 동적 혼합"),
    ("z3b", "gru_v8p2z3b", "gru_v8p2z3b", "clean 쪽 증강 (속도 변화 + 무작위 EQ)"),
    ("z3d", "gru_v8p2z3d", "gru_v8p2z3d", "clean 쪽 증강 강화 (p 0.7, ±9 dB)"),
    ("z3e", "gru_v8p2z3e", "gru_v8p2z3e", "clean 쪽 증강 추가 강화 (p 0.8, ±12 dB)"),
    ("zw80", "gru_v8p2zw80", "gru_v8p2zw80", "WiSE-FT: 0.2 z3e + 0.8 z6a (외부 잡음·음성 학습)"),
    ("z7w", "gru_v8p2z7w", "gru_v8p2z7w", "BiGRU H 384로 확장 + 외부 데이터 혼합"),
    ("z8w", "gru_v8p2z8w", "gru_v8p2z8w", "BiGRU H 512로 확장"),
    ("z9b", "gru_v8p2z9b", "gru_v8p2z9b", "극좌표 복소 마스크 M = m·g·e^{jφ} (위상·이득 헤드)"),
    ("z10a", "gru_v8p2z10a", "gru_v8p2z10a", "외부 잡음 코퍼스 6종으로 미세조정"),
    ("z11a", "gru_v8p2z11a", "gru_v8p2z11a", "합성 잡음 + 잡음 스펙트럼 모양 무작위화"),
]

# Experiments not adopted: (name, candidate config, reference config, splits, reason, doc). Deltas are mean differences
# of the eval.py rows (unpaired); the paired z quoted in the reason comes from the doc.
NOT_ADOPTED = [
    ("MetricGAN+ (gru_v6m1/m2/m3)", None, None, (),
     "학습된 판별기가 PESQ를 따라가지 못함 (상관 0.00/-0.08), 생성기가 판별기를 속임. 최고 val 2.6977/2.6688/2.6502 "
     "(v5b 2.6962 대비 +0.002/-0.027/-0.046, 학습 로그 기준, eval.py 행 없음)", "exp/r2-dpesq:docs/exp_r2_mgan.md"),
    ("CRM (v5b에서 이어서, gru_v6a)", "gru_v6a_off", "gru_v5b_off", ("validation", "val_remix"),
     "epoch 2가 선택되어 사실상 v5b와 같음 (paired z 0.04 / 1.20)", "exp/r2-dpesq:docs/exp_r2_v6.md"),
    ("CRM 처음부터 학습 (gru_v7a)", "gru_v7a_off", "gru_v5b_off", ("validation", "val_remix"),
     "300 epoch 학습 후에도 v5b보다 낮은 수준에서 정체", "exp/r2-dpesq:docs/exp_r2_v7.md"),
    ("잡음 인식 입력 (gru_v6b)", "gru_v6b_off", "gru_v5b_off", ("validation", "val_remix"),
     "dsp-v8 잡음 PSD + DD xi 입력을 더해도 차이 없음 (paired z 0.18 / -0.98)", "exp/r2-dpesq:docs/exp_r2_v6.md"),
    ("균일 model soup (soup_b)", "gru_soup_b_off", "gru_v5b_off", ("validation", "val_remix"),
     "미세조정 단계 가중치 평균이 v5b 이득을 희석 (paired z -3.22 / -3.60)", "exp/r2-soup:docs/exp_r2_soup.md"),
    ("마스크 앙상블 (E1g 기하평균)", "ens_e1g", "gru_v8p2x_rmsn", ("validation", "val_remix"),
     "평균이 PESQ 미세조정된 마스크를 약하게 만듦; 산술평균 E1/E2는 더 나쁨 (z -2.73 / -4.10)", "exp/r2-ens:docs/exp_r2_ens.md"),
    ("마스크 후처리 (SNR 적응 γ)", "gru_v5b_mpost", "gru_v5b_off", ("validation", "val_remix"),
     "train에서 튜닝한 마스크 날카롭게 하기가 held-out에서는 음성도 제거 (train-val 격차 0.45)",
     "exp/r2-mpost:docs/exp_r2_mpost.md"),
    ("미분 PESQ 변형 (gru_v8p3)", "gru_v8p3_rmsn", "gru_v8p2x_rmsn", ("validation", "val_remix"),
     "같은 단계의 v8p2x + rms_norm이 더 높음", "exp/r2-dpesq:docs/exp_r2_dpesq.md"),
    ("BiGRU H 384 확장 (z4w)", "gru_v8p2z4w", "gru_v8p2z3e", ("validation", "val_remix", "gen_unseen_test"),
     "폭을 늘려도 일반화 이득 없음 (G_unseen paired -0.015, z -3.0)", "exp/r2-final:docs/r2_gen_suite.md"),
    ("외부 데이터 직접 학습 (z6a)", "gru_v8p2z6a", "gru_v8p2z3e", ("validation", "val_remix", "gen_unseen_test"),
     "unseen 잡음 +0.35, 그러나 validation -0.035 / val_remix -0.027로 규칙 미달 → WiSE-FT (zw80)로 대체",
     "exp/r2-final:docs/exp_r2_ext.md"),
    ("대조 실험 (z7, H 256)", "gru_v8p2z7", "gru_v8p2zw80", ("validation", "gen_unseen_test", "gen_multi_test"),
     "일반화 세트 pooled Δ -0.001 (z -0.2): 주 기준 미달", "exp/r2-final:docs/exp_r2_ext.md"),
    ("챌린지 잡음 확대·저 SNR (z8c)", "gru_v8p2z8c", "gru_v8p2z7w", ("validation", "gen_unseen_test", "gen_multi_test"),
     "pooled Δ -0.011 (z -3.0): 주 기준 미달", "exp/r2-final:docs/exp_r2_ext.md"),
    ("극좌표 위상 마스크만 (z9a)", "gru_v8p2z9a", "gru_v8p2z8w", ("validation", "gen_unseen_test", "gen_multi_test"),
     "규칙은 통과했으나 z9b (위상 + 이득)가 모든 세트에서 더 높음", "exp/r2-final:docs/exp_r2_ext.md"),
    ("외부 잡음 미세조정 변형 (z10b)", "gru_v8p2z10b", "gru_v8p2z9b",
     ("validation", "gen_unseen_test", "gen_unseen2_test", "gen_multi_test"),
     "규칙은 통과했으나 z10a의 pooled 평균이 더 높음 (3.0823 vs 3.0774)", "exp/r2-final:docs/exp_r2_ext.md"),
    ("시간 이동 TTA (K=2)", "gru_v8p2z10a_tta2", "gru_v8p2z10a",
     ("validation", "gen_unseen_test", "gen_unseen2_test", "gen_multi_test"),
     "pooled Δ +0.0035, z 1.81 < 2.5 (외부 아이디어 기준); CPU 시간 약 2배", "exp/r2-final:docs/exp_r2_ext.md"),
    ("0.66 kHz 선 성분 캡 (lc_low02)", "gru_v8p2z10a_lc_low02", "gru_v8p2z10a",
     ("validation", "gen_unseen_dev", "gen_unseen2_dev", "gen_multi_dev"),
     "누설 bin이 음성 bin이기도 해서 PESQ 대폭 하락 (dev z -16 ~ -20)", "exp/r2-final:docs/exp_r2_ext.md"),
    ("합성 babble (z11b)", None, None, (),
     "dev 선택 지표 3.1060 < z10a 3.1233 (epoch 6 이후 하락), test 평가 없이 종료", "exp/r2-final:docs/exp_r2_ext.md"),
    ("잡음 유형별 dsp/gru 혼합 (분석)", None, None, (),
     "유형별 혼합 가중치의 상한 이득 약 +0.02, 라우팅은 모든 유형에서 gru 선택 → 이득 0", "exp/r2-diag:docs/r2_diag.md"),
    ("사전학습 모델 zero-shot (DFN3)", "ext_dfn3", "gru_v8p2z3e", ("validation", "gen_unseen_test", "gen_multi_test"),
     "공개 모델 중 최고지만 unseen 잡음에서 z3e보다 -0.75", "exp/r2-final:docs/r2_gen_suite.md"),
]

SPLIT_KO = {"validation": "validation", "val_remix": "val_remix", "gen_unseen_test": "G_unseen_test",
            "gen_unseen2_test": "G_unseen2_test", "gen_unseen3_test": "G_unseen3_test", "gen_multi_test": "G_multi_test",
            "gen_low": "G_low", "gen_unseen_dev": "G_unseen_dev", "gen_unseen2_dev": "G_unseen2_dev",
            "gen_multi_dev": "G_multi_dev"}

CORPUS_KO = {"musan": "MUSAN", "esc50": "ESC-50", "demand": "DEMAND", "wham": "WHAM!", "us8k": "UrbanSound8K",
             "fsd50k": "FSD50K", "cochl": "CochlScene", "tau": "TAU 2020 Mobile", "NOISEX-92": "NOISEX-92",
             "Nonspeech": "Nonspeech"}


def fmt(v, nd=4):
    return NA if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def write_table(name: str, title: str, header: list[str], rows: list[list], notes: list[str]) -> None:
    with open(OUT / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md += [""] + [f"- {n}" for n in notes]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- tables
def table_t1(res: Results) -> list[str]:
    rows, missing = [], []
    for label, cfg in T1_MODELS:
        if cfg is None:
            rows.append([label, fmt(TA_EXAMPLE["pesq"]), NA, NA, NA, NA, fmt(TA_EXAMPLE["snr"], 2), "과제 공지"])
            missing.append(f"T1 {label}: SNR별 PESQ 없음 (공지에 전체 평균만 있음)")
            continue
        r = res.get(cfg, "validation", allow_dirty=(cfg == "noisy"))
        if r is None:
            if "z12" not in cfg:
                missing.append(f"T1 {label}: validation 행 없음")
            continue
        p = r.per_snr
        src = r.hash
        rows.append([label, fmt(r.pesq), fmt(p.get(0)), fmt(p.get(5)), fmt(p.get(10)), fmt(p.get(15)),
                     fmt(r.snr, 2), src])
    write_table("T1_validation", "표 1. validation 비교 (164개 파일, PESQ-WB / 출력 SNR)",
                ["모델", "PESQ 전체", "PESQ 0 dB", "PESQ 5 dB", "PESQ 10 dB", "PESQ 15 dB", "SNR (dB)", "출처 (커밋)"],
                rows,
                ["출처: results/experiments.csv (scripts/eval.py, 16-bit 출력). 조교 예시 모델은 과제 공지 값.",
                 "noisy 행은 과제 기준선 재현 행 (7dc2b45-dirty)으로, 깨끗한 해시 행이 없어 예외로 사용.",
                 "2차 모델은 rms_norm 입력 정규화 후 출력 레벨을 되돌리지 않으므로 출력 SNR이 낮음 (PESQ만 목표)."])
    return missing


def table_t2(res: Results, hidden: dict) -> tuple[list[str], list[dict]]:
    sets = ["validation", "val_remix", "gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test",
            "gen_low"]
    rows, data, missing = [], [], []
    for short, model, cfg, change in LINEAGE:
        vals = {s: res.get(cfg, s) for s in sets}
        if vals["validation"] is None:
            missing.append(f"T2 {model}: validation 행 없음")
        h = hidden.get(model)
        hid = NA if h is None else (f"{h[1]:.4f} ({h[0]})" if h[1] is not None else f"대기 ({h[0]})")
        rows.append([short, change] + [fmt(vals[s].pesq) if vals[s] else NA for s in sets]
                    + [fmt(vals["validation"].snr, 2) if vals["validation"] else NA, hid])
        data.append({"short": short, "model": model, **{s: (vals[s].pesq if vals[s] else None) for s in sets},
                     "val_snr": vals["validation"].snr if vals["validation"] else None,
                     "hidden": h[1] if h else None})
    write_table("T2_lineage", "표 2. 2차 채택 모델 계보 (PESQ-WB)",
                ["단계", "변경 내용", "validation", "val_remix", "G_unseen_test", "G_unseen2_test", "G_unseen3_test",
                 "G_multi_test", "G_low", "validation SNR (dB)", "숨겨진 테스트"], rows,
                ["출처: results/experiments.csv (깨끗한 해시 행), 채택 이력은 r2-prep의 promote 병합 커밋.",
                 "— = 해당 세트를 평가하지 않음 (G_unseen2는 z9b부터, G_unseen3는 z11a부터 만들어짐).",
                 "숨겨진 테스트 점수는 docs/leaderboard.md의 Calibration 표에서만 읽음; '대기'는 제출했지만 점수 미공개.",
                 "v5b, v8p2는 입력 레벨 정규화 없음 (level norm off); v8p2x부터 rms_norm."])
    return missing, data


def table_t3(res: Results) -> list[str]:
    rows, missing = [], []
    for name, cand, ref, splits, reason, doc in NOT_ADOPTED:
        deltas = []
        for s in splits:
            a, b = res.get(cand, s), res.get(ref, s)
            if a is None or b is None:
                missing.append(f"T3 {name}: {s} 행 없음 ({cand if a is None else ref})")
                continue
            deltas.append(f"{SPLIT_KO.get(s, s)} {a.pesq - b.pesq:+.4f}")
        rows.append([name, ref or NA, "; ".join(deltas) if deltas else "eval.py 행 없음 (사유 참고)", reason, doc])
    write_table("T3_not_adopted", "표 3. 채택하지 않은 실험 (기준 모델 대비 PESQ 차이)",
                ["실험", "기준 모델", "측정 차이 (후보 - 기준)", "채택하지 않은 이유", "근거 문서"], rows,
                ["차이는 results/experiments.csv의 두 eval.py 평균의 차 (비대응); 이유에 적힌 z는 문서의 paired 분석 값.",
                 "기준 모델 = 당시의 제출 후보 (실험 시점 기준)."])
    return missing


def _per_file(cfg: str, split: str, dirs: list[Path]) -> pd.DataFrame | None:
    p, m = find_perfile(cfg, split, dirs), manifest(split)
    if p is None or m is None:
        return None
    df = pd.read_csv(p)
    man = pd.read_csv(m, encoding="utf-8-sig")[["segment_id", "noise_collection"]]
    df = df.merge(man, on="segment_id", how="left")
    df["noisy_pesq"] = df["pesq"] - df["delta_pesq"]
    return df


def table_t4(dirs: list[Path], model: str = "gru_v8p2z11a") -> list[str]:
    sets = ["validation", "gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test", "gen_low"]
    corp_rows, cat_frames, missing = [], [], []
    for s in sets:
        df = _per_file(model, s, dirs)
        if df is None:
            missing.append(f"T4 {model}: {s} 파일별 CSV 없음")
            continue
        for col, g in df.groupby("noise_collection"):
            name = " + ".join(CORPUS_KO.get(c, c) for c in str(col).split("+"))
            corp_rows.append([SPLIT_KO[s], name, len(g), fmt(g["noisy_pesq"].mean(), 3), fmt(g["pesq"].mean(), 3),
                              fmt(g["delta_pesq"].mean(), 3), fmt(g["snr_db"].mean(), 2)])
        g = df.assign(set=SPLIT_KO[s])
        cat_frames.append(g)
    write_table("T4a_corpus_z11a", f"표 4a. {model}: 세트·코퍼스별 PESQ-WB",
                ["세트", "잡음 코퍼스", "파일 수", "noisy PESQ", "z11a PESQ", "향상 (Δ)", "출력 SNR (dB)"], corp_rows,
                ["출처: eval.py 파일별 CSV (outputs/<config>/eval_<split>.csv, git 미포함) + 각 세트 samples.csv의 "
                 "noise_collection.", "G_multi는 두 코퍼스를 같은 전력으로 합친 0 dB 혼합."])
    if cat_frames:
        allc = pd.concat(cat_frames)
        allc = allc[~allc["set"].eq("G_multi_test")]
        agg = (allc.groupby(["set", "noise_collection", "noise_category"])
               .agg(n=("pesq", "size"), pesq=("pesq", "mean"), noisy=("noisy_pesq", "mean"), d=("delta_pesq", "mean"))
               .reset_index())
        agg = agg[agg["n"] >= 8].sort_values("pesq")
        unseen = agg[agg["set"].str.startswith("G_unseen")].head(10).assign(group="unseen 잡음 (하위 10)")
        low = agg[agg["set"].eq("G_low")].head(5).assign(group="G_low (하위 5)")
        rows = [[r.group, r.set, CORPUS_KO.get(r.noise_collection, r.noise_collection), r.noise_category, int(r.n),
                 fmt(r.noisy, 3), fmt(r.pesq, 3), fmt(r.d, 3)] for r in pd.concat([unseen, low]).itertuples()]
        write_table("T4b_weakest_z11a", f"표 4b. {model}: PESQ가 가장 낮은 잡음 유형 (파일 8개 이상)",
                    ["구분", "세트", "코퍼스", "잡음 유형", "파일 수", "noisy PESQ", "z11a PESQ", "향상 (Δ)"], rows,
                    ["unseen 잡음 = G_unseen / G_unseen2 / G_unseen3 test (학습에 없는 녹음, SNR -5/0/5/10 dB). "
                     "WHAM!의 loc* 는 녹음 장소 (카페·식당·바 babble).",
                     "G_low는 validation 잡음을 -5 / -10 dB로 다시 섞은 세트 (보이는 잡음 유형, 낮은 SNR).",
                     "G_multi_test는 유형 조합이 많아 제외 (표 4a 참고)."])
    return missing


# ------------------------------------------------------------------------------------------------------ figures
def setup_fonts() -> str:
    for name in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            break
    else:
        raise SystemExit("No Hangul font (Malgun Gothic / NanumGothic) found for matplotlib")
    plt.rcParams.update({"font.family": name, "axes.unicode_minus": False, "font.size": 10, "savefig.dpi": 300,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    return name


def _box(ax, x, y, w, h, text, fc="#f4f7fb", ec=C1, size=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def _arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=INK2, lw=1.1))


def fig_f1() -> None:
    fig, ax = plt.subplots(figsize=(14, 3.9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 3.7)
    ax.axis("off")
    w, step = 1.7, 2.0
    xs = [1.0 + step * i for i in range(7)]
    labels = ["입력 WAV\n16 kHz, 48000 샘플", "rms_norm\nx · 0.07913 / rms(x)", "STFT\nn_fft 512, hop 128\nHann 창",
              "|X| → log1p\n→ 주파수별 정규화", "Conv2d ×2\n+ BiGRU 2층", "마스크 헤드\nm, φ, g", "복소 마스크\nM = m · g · exp(jφ)"]
    for x, t in zip(xs, labels):
        _box(ax, x, 2.75, w, 1.15, t)
    for x0, x1 in zip(xs, xs[1:]):
        _arrow(ax, (x0 + w / 2 + 0.02, 2.75), (x1 - w / 2 - 0.02, 2.75))
    bx = [xs[6], xs[5], xs[4], xs[3]]
    blabels = ["Y = M ⊙ X\n(잡음 STFT에 적용)", "iSTFT\n(같은 창·hop)", "피크 0.99 제한\n(레벨 복원 없음)",
               "16-bit PCM WAV\n같은 이름·길이"]
    for x, t in zip(bx, blabels):
        _box(ax, x, 0.75, w, 1.15, t, fc="#fff6ef", ec=C2)
    _arrow(ax, (xs[6] + 0.35, 2.16), (xs[6] + 0.35, 1.34))
    for x0, x1 in zip(bx, bx[1:]):
        _arrow(ax, (x0 - w / 2 - 0.02, 0.75), (x1 + w / 2 + 0.02, 0.75))
    # bypass: the complex STFT (with the noisy phase) goes straight to the masking step
    ax.plot([xs[2], xs[2], xs[6] - 0.35], [2.16, 1.75, 1.75], color=INK2, lw=1.1)
    _arrow(ax, (xs[6] - 0.35, 1.75), (xs[6] - 0.35, 1.34))
    ax.text((xs[2] + xs[6]) / 2, 1.83, "복소 STFT X (잡음 위상 포함)", fontsize=8.5, color=INK2, ha="center", va="bottom")
    ax.text(0.15, 3.55, "추론 흐름 (main.py, gru_v8p2z11a + rms_norm, CPU)", fontsize=11, color=INK, weight="bold")
    fig.savefig(OUT / "F1_flow.png", bbox_inches="tight")
    plt.close(fig)


def model_layers(weights: Path) -> list[tuple[str, str, int]]:
    import torch

    ck = torch.load(weights, map_location="cpu", weights_only=True)
    sd, cfg = ck["model_state"], ck["model_cfg"]
    groups = {"norm": 0, "conv": 0, "inp": 0, "gru": 0, "out": 0, "out_phase": 0, "out_gain": 0}
    for k, v in sd.items():
        if k in ("feat_mean", "feat_std", "window"):
            continue
        top = k.split(".")[0]
        key = "norm" if top.startswith("norm_") else top
        groups[key] = groups.get(key, 0) + v.numel()
    h = cfg["hidden"]
    nb = cfg["n_fft"] // 2 + 1
    inp_in = sd["inp.weight"].shape[1]
    ch = cfg.get("conv_channels", 16)
    total = sum(groups.values())
    return [
        ("입력 파형", "(B, 48000)", 0),
        ("STFT 크기 |X|, log1p, 주파수별 정규화", f"(B, {nb}, T=376)", groups["norm"]),
        (f"Conv2d 1→{ch}, 3×3, stride (1,2) + GroupNorm + PReLU", f"(B, {ch}, T, {(nb + 1) // 2})", 0),
        (f"Conv2d {ch}→{ch}, 3×3, stride (1,2) + GroupNorm + PReLU", f"(B, {ch}, T, {inp_in // ch})", groups["conv"]),
        (f"펼치기 + Linear {inp_in}→{h} + ReLU", f"(B, T, {h})", groups["inp"]),
        (f"BiGRU 2층, 은닉 {h} (양방향)", f"(B, T, {2 * h})", groups["gru"]),
        (f"헤드 m: Linear {2 * h}→{nb}, sigmoid", f"(B, {nb}, T)", groups["out"]),
        (f"헤드 φ: Linear {2 * h}→{nb}, π·tanh", f"(B, {nb}, T)", groups["out_phase"]),
        (f"헤드 g: Linear {2 * h}→{nb}, 1+0.5·tanh", f"(B, {nb}, T)", groups["out_gain"]),
        ("합계", f"{total:,} 파라미터", total),
    ]


def fig_f2(weights: Path) -> list[str]:
    if not weights.is_file():
        return [f"F2: {weights.relative_to(REPO)} 없음"]
    layers = model_layers(weights)
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(layers) + 0.6)
    ax.axis("off")
    for i, (name, shape, n) in enumerate(layers):
        y = len(layers) - i - 0.2
        last = i == len(layers) - 1
        head = name.startswith("헤드")
        _box(ax, 3.6, y, 6.4, 0.7, name, fc="#fff6ef" if head else ("#eef7f3" if last else "#f4f7fb"),
             ec=C2 if head else (C3 if last else C1))
        ax.text(7.0, y, shape, va="center", fontsize=9, color=INK)
        if n and not last:
            pre = "Conv 2층 합 " if name.startswith("Conv2d") else ""
            ax.text(9.95, y, f"{pre}{n:,}", va="center", ha="right", fontsize=9, color=INK2)
        if 0 < i <= 6:  # input -> ... -> BiGRU -> first head (the three heads run in parallel on the BiGRU output)
            _arrow(ax, (3.6, y + 0.64), (3.6, y + 0.36))
        if head and i == 7:
            ax.text(7.0, y + 0.5, "세 헤드는 BiGRU 출력에 병렬 적용 → M = m·g·exp(jφ)", va="center", fontsize=8,
                    color=INK2)
    ax.text(7.0, len(layers) + 0.35, "출력 텐서 크기", fontsize=9, color=INK2)
    ax.text(9.95, len(layers) + 0.35, "파라미터 수", fontsize=9, color=INK2, ha="right")
    ax.text(0.4, len(layers) + 0.35, f"모델 구조 ({weights.stem})", fontsize=11, weight="bold", color=INK)
    fig.savefig(OUT / "F2_model.png", bbox_inches="tight")
    plt.close(fig)
    return []


def fig_f3(data: list[dict]) -> None:
    x = list(range(len(data)))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for key, label, c, mk in (("validation", "validation", C1, "o"), ("gen_unseen_test", "G_unseen_test", C2, "s"),
                              ("gen_unseen2_test", "G_unseen2_test", C3, "^")):
        ys = [math.nan if d[key] is None else d[key] for d in data]  # NaN breaks the line at unmeasured steps
        pts = [(i, y) for i, y in zip(x, ys) if not math.isnan(y)]
        ax.plot(x, ys, color=c, lw=2, marker=mk, ms=7, label=label, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{pts[-1][1]:.3f}", pts[-1], xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    hid = [(i, d["hidden"]) for i, d in zip(x, data) if d["hidden"] is not None]
    if hid:
        ax.scatter([h[0] for h in hid], [h[1] for h in hid], marker="*", s=200, color=INK, zorder=5,
                   label="숨겨진 테스트 (리더보드)")
        for i, v in hid:
            ax.annotate(f"{v:.4f}", (i, v), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [d["short"] for d in data], rotation=0, fontsize=8.5)
    ax.set_ylabel("PESQ-WB")
    ax.set_xlabel("채택 순서 (2차, 왼쪽 → 오른쪽; 선이 끊긴 곳은 그 세트를 평가하지 않은 단계)")
    ax.set_title("2차 채택 모델 계보: 세트별 PESQ-WB", loc="left", fontsize=11, weight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    fig.savefig(OUT / "F3_lineage.png", bbox_inches="tight")
    plt.close(fig)


def fig_f4(data: list[dict], res: Results) -> None:
    pts = [(d["val_snr"], d["validation"], d["short"]) for d in data if d["validation"] is not None]
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    for a in (ax, zx):
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=C1, lw=1.5, marker="o", ms=7, markeredgecolor="white",
               markeredgewidth=1.2, zorder=3, label="2차 채택 모델 (채택 순서로 연결)")
    for s, p, name in pts:
        if name in ("v5b", "v8p2"):
            ax.annotate(name, (s, p), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    r = res.get("dsp_k", "validation")
    if r:
        ax.scatter([r.snr], [r.pesq], marker="D", s=50, color=C2, zorder=3, label="1차 dsp-v7")
    ax.scatter([TA_EXAMPLE["snr"]], [TA_EXAMPLE["pesq"]], marker="s", s=50, color=C3, zorder=3, label="조교 예시 모델")
    # zoom on the rms_norm models (v8p2x onward), every point labelled, alternating sides to avoid collisions
    zoom = [p for p in pts if p[0] < 3]
    for k, (s, p, name) in enumerate(sorted(zoom, key=lambda q: q[1])):
        off = {"z10a": (0, 9), "z11a": (0, -13)}.get(name, (8 if k % 2 == 0 else -8, -2))
        zx.annotate(name, (s, p), xytext=off, textcoords="offset points", fontsize=8, color=INK,
                    ha="center" if name in ("z10a", "z11a") else ("left" if k % 2 == 0 else "right"))
    if zoom:
        xs, ys = [p[0] for p in zoom], [p[1] for p in zoom]
        zx.set_xlim(min(xs) - 0.4, max(xs) + 0.4)
        zx.set_ylim(min(ys) - 0.02, max(ys) + 0.02)
        ax.add_patch(plt.Rectangle((min(xs) - 0.4, min(ys) - 0.02), max(xs) - min(xs) + 0.8,
                                   max(ys) - min(ys) + 0.04, fill=False, ec=INK2, lw=0.8, ls="--"))
    ax.set_xlabel("validation 출력 SNR (dB)")
    zx.set_xlabel("validation 출력 SNR (dB)")
    ax.set_ylabel("validation PESQ-WB")
    ax.set_title("전체", loc="left", fontsize=10, weight="bold")
    zx.set_title("확대: rms_norm 모델 (점선 상자)", loc="left", fontsize=10, weight="bold")
    ax.legend(loc="center left", fontsize=8.5)
    fig.suptitle("PESQ와 출력 SNR의 trade-off (validation)", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F4_pesq_vs_snr.png", bbox_inches="tight")
    plt.close(fig)


TRAIN_LOGS = [("gru_v8p2 (첫 PESQ 손실)", "exp/r2-dpesq", "logs/train_log_v8p2.csv"),
              ("gru_v8p2z10a", "exp/r2-final", "logs/train_log_v8p2z10a.csv"),
              ("gru_v8p2z11a", "exp/r2-final", "logs/train_log_v8p2z11a.csv")]


def fig_f5() -> list[str]:
    missing, logs = [], []
    for title, ref, path in TRAIN_LOGS:
        text, _ = read_text(path, (ref,))
        if text is None:
            missing.append(f"F5: {ref}:{path} 없음")
            continue
        logs.append((title, pd.read_csv(io.StringIO(text))))
    fig, axes = plt.subplots(2, len(logs), figsize=(4.2 * len(logs), 6), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (title, df) in enumerate(logs):
        ax, bx = axes[0, j], axes[1, j]
        for col, label, c, ls in (("val_pesq", "validation", C1, "-"), ("gu_dev_pesq", "G_unseen_dev", C2, "-"),
                                  ("gu2_dev_pesq", "G_unseen2_dev", C3, "--"), ("gm_dev_pesq", "G_multi_dev", C4, ":")):
            if col in df and df[col].notna().any():
                d = df[df[col].notna()]
                ax.plot(d["epoch"], d[col], color=c, lw=1.6, ls=ls, label=label)
        if "best_pesq" in df and "sel_pesq" not in df:
            pass
        d = df[df["gap"].notna()]
        bx.plot(d["epoch"], d["gap"], color=INK2, lw=1.4)
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
        bx.set_xlabel("epoch (해당 실행 기준)")
        if j == 0:
            ax.set_ylabel("PESQ-WB")
            bx.set_ylabel("train64 - validation")
    fig.suptitle("학습 곡선: validation·dev PESQ (위)와 train64 격차 (아래)", x=0.01, ha="left", fontsize=11,
                 weight="bold")
    handles, labels = {}, []
    for a in axes[0]:
        for h, l in zip(*a.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper right", ncol=4, fontsize=8.5,
               bbox_to_anchor=(0.995, 0.995))
    fig.savefig(OUT / "F5_training_curves.png", bbox_inches="tight")
    plt.close(fig)
    return missing


def fig_f6(res: Results) -> list[str]:
    models = [("gru_v5b", "gru_v5b_off", C1, "o", "-"), ("gru_v8p2zw80", "gru_v8p2zw80", C2, "s", "--"),
              ("gru_v8p2z11a", "gru_v8p2z11a", C3, "^", "-")]
    missing = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2, 1.2]})
    for ax, split, snrs, title in ((axes[0], "validation", [0, 5, 10, 15], "validation (보이는 잡음)"),
                                   (axes[1], "gen_low", [-10, -5], "G_low (보이는 잡음, 낮은 SNR)")):
        for label, cfg, c, mk, ls in models:
            r = res.get(cfg, split)
            if r is None or not all(s in r.per_snr for s in snrs):
                missing.append(f"F6 {label}: {split} SNR별 값 없음")
                continue
            ys = [r.per_snr[s] for s in snrs]
            ax.plot(snrs, ys, color=c, marker=mk, ls=ls, lw=2, ms=7, markeredgecolor="white", markeredgewidth=1.2,
                    label=label)
            dy = {"gru_v8p2z11a": 6, "gru_v8p2zw80": -6}.get(label, 0)
            ax.annotate(f"{ys[-1]:.2f}", (snrs[-1], ys[-1]), xytext=(8, dy), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_xticks(snrs, [f"{s} dB" for s in snrs])
        ax.set_xlabel("입력 SNR")
        ax.set_title(title, loc="left", fontsize=10, weight="bold")
    axes[0].set_ylabel("PESQ-WB")
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("입력 SNR별 PESQ-WB", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F6_per_snr.png", bbox_inches="tight")
    plt.close(fig)
    return missing


# ------------------------------------------------------------------------------------------------------- README
README = """# 최종 보고서 자료 (표·그림)

생성: `conda run -n nrc python scripts/report/make_assets.py` (다시 실행하면 전부 새로 씀; z12 행이 생기면 자동 반영).
입력: `results/experiments.csv` (깨끗한 해시 행만; 읽은 곳: {sources}), 각 문서, `logs/train_log_*.csv`,
eval.py 파일별 CSV (`outputs/<config>/eval_<split>.csv`, git 미포함; 찾은 폴더: {perfile}).
숨겨진 테스트 점수는 `docs/leaderboard.md`의 Calibration 표에서만 읽습니다.
그림: matplotlib, 300 dpi, 글꼴 {font}, 색맹 안전 팔레트 (dataviz 기본 팔레트 1-4번 슬롯, 선 모양·마커로 이중 부호화).

| 자료 | 파일 | 보고서 절 (docs/final_report/outline.md) |
|---|---|---|
| 표 1 validation 비교 | T1_validation.md / .csv | 5. 결과 (표 1) |
| 표 2 2차 채택 모델 계보 | T2_lineage.md / .csv | 2. 회차별 진행 과정, 5. 결과 (표 3) |
| 표 3 채택하지 않은 실험 | T3_not_adopted.md / .csv | 2. 회차별 진행 과정 (실패·미채택 실험) |
| 표 4a z11a 세트·코퍼스별 PESQ | T4a_corpus_z11a.md / .csv | 5. 결과 (표 3), 7. 한계 |
| 표 4b z11a 약한 잡음 유형 | T4b_weakest_z11a.md / .csv | 6. 청취 분석, 7. 한계 |
| 그림 1 추론 흐름도 | F1_flow.png | 3. 알고리즘 (`r2_flow.png` 자리) |
| 그림 2 모델 구조도 (층 크기·파라미터) | F2_model.png | 3. 알고리즘 (`r2_arch.png` 자리) |
| 그림 3 계보: validation / G_unseen / G_unseen2 + 숨겨진 점수 | F3_lineage.png | 2. 회차별 진행 과정, 5. 결과 |
| 그림 4 PESQ vs SNR trade-off | F4_pesq_vs_snr.png | 5. 결과, 7. 한계 (SNR 하락) |
| 그림 5 학습 곡선 (v8p2, z10a, z11a) | F5_training_curves.png | 4. 데이터와 학습 설정 |
| 그림 6 SNR별 PESQ (v5b / zw80 / z11a) | F6_per_snr.png | 5. 결과 (표 2 보조) |
| 스펙트로그램 (기존, z10a) | ../../figures/r2_final/{{babble,broadband,tonal,impulsive,low_snr}}.png, 설명 ../../figures/r2_final/README.md (exp/r2-final) | 6. 스펙트로그램과 청취 분석 |
| 0.66 kHz 선 성분 분석 (기존) | ../../figures/r2_line_bins.png (exp/r2-final) | 6. 청취 분석, 7. 한계 |
| 청취 자료 (git 미포함) | listening/r2/index.md (`scripts/report/make_listening.py`) | 6. 청취 분석 |

## 채우지 못한 값
{missing}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", nargs="*", default=list(DEFAULT_REFS))
    ap.add_argument("--perfile-dirs", nargs="*", default=["outputs", "../OPR_HR_aug/outputs"])
    ap.add_argument("--weights", default="weights/gru_v8p2z11a.pt")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = [(REPO / d).resolve() for d in args.perfile_dirs]
    res = Results(tuple(args.refs))
    lb, _ = read_text("docs/leaderboard.md")
    subs, _ = read_text("docs/submissions.md")
    hidden = hidden_scores(lb or "", subs or "")
    font = setup_fonts()

    missing = table_t1(res)
    m2, lineage = table_t2(res, hidden)
    missing += m2 + table_t3(res) + table_t4(dirs)
    fig_f1()
    missing += fig_f2(REPO / args.weights)
    fig_f3(lineage)
    fig_f4(lineage, res)
    missing += fig_f5() + fig_f6(res)
    for model, (tag, score) in hidden.items():
        if score is None:
            missing.append(f"숨겨진 테스트 점수 대기: {model} ({tag})")
    missing.append("1차 dsp-v7 숨겨진 테스트 점수: docs/leaderboard.md에 기록 없음")
    (OUT / "README.md").write_text(README.format(
        sources=", ".join(res.sources), perfile=", ".join(d.relative_to(REPO.parent).as_posix() for d in dirs if d.is_dir()),
        font=font, missing="\n".join(f"- {m}" for m in missing) or "- 없음"), encoding="utf-8")
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT.relative_to(REPO)}; rows {len(res.rows)} from {res.sources}")
    for m in missing:
        print("missing:", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
