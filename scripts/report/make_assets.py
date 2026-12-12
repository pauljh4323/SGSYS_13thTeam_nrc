"""Final-report assets for the P2-era submission -> docs/final_report/assets/ (+ listening/r2_final/).

    conda run -n nrc python scripts/report/make_assets.py [--final <config>] [--final-hidden-key <key>]

Tables T1-T3 and figures F1-F5 (the report's main assets), plus supplements S1 (round-2 lineage), S2 (experiments not
adopted) and S3 (z11a branch structure). Rerunnable from a fresh shell; every number is read, nothing is typed in except the TA
example model (course notice) and the short Korean descriptions:
- results/experiments.csv: clean-hash rows only, union of the working tree and --refs (missing refs are skipped);
- results/perfile/<config>/<split>.csv: committed per-file eval CSVs (gru_v8p2z11a, r2post_p2 and --final for all seven
  sets). All missing ones are listed and the script exits 1 before writing anything;
- docs/leaderboard.md Calibration table: the only source of hidden-test scores;
- docs/exp_r2_post.md: P2 CPU time per file ((d) fresh-venv run); weights/*.pt: parameter counts (weights_only=True);
- F5 reads audio: data/ (noisy, clean), outputs/gru_v8p2z11a/<split>/ and outputs/r2post_p2/<split>/ (cached 16-bit
  model outputs, git-ignored); the PESQ values in its titles come from the committed per-file CSVs.
--final <config> adds the final model (eval config name, e.g. the P3a / P3b / P2-ens config) to T1, T2, F2, F3 and F4.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sources import (DEFAULT_REFS, PERFILE, REPO, Results, hidden_scores, manifest, read_text)  # noqa: E402

OUT = REPO / "docs/final_report/assets"
LISTEN = REPO / "listening/r2_final"
NA = "—"

# Colour-blind-safe categorical slots (dataviz reference palette, light mode); every series also differs in marker / line.
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e3e3e3", "#9a9a9a"

TA_EXAMPLE = {"pesq": 1.6922, "snr": 13.06}  # course notice (TA example model, validation)

Z11A, P2 = "gru_v8p2z11a", "r2post_p2"
SETS = ["validation", "val_remix", "gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test", "gen_low"]
POOL4 = ["gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test"]  # gate's pooled 4-set
SPLIT_KO = {"validation": "validation", "val_remix": "val_remix", "gen_unseen_test": "G_unseen_test",
            "gen_unseen2_test": "G_unseen2_test", "gen_unseen3_test": "G_unseen3_test", "gen_multi_test": "G_multi_test",
            "gen_low": "G_low", "gen_unseen_dev": "G_unseen_dev", "gen_unseen2_dev": "G_unseen2_dev",
            "gen_multi_dev": "G_multi_dev"}
CORPUS_KO = {"musan": "MUSAN", "esc50": "ESC-50", "demand": "DEMAND", "wham": "WHAM!", "us8k": "UrbanSound8K",
             "fsd50k": "FSD50K", "cochl": "CochlScene", "tau": "TAU 2020 Mobile", "NOISEX-92": "NOISEX-92",
             "Nonspeech": "Nonspeech"}

# T1 / F2 / F3 models. cfg = eval config of the validation row; set_cfg = config of the other sets' rows / per-file CSVs;
# hid = model key in the docs/leaderboard.md Calibration table.
T1_MODELS = [
    dict(label="잡음 입력 (noisy)", short="noisy", cfg="noisy"),
    dict(label="조교 예시 모델 (과제 공지)", short="조교 예시", ta=True),
    dict(label="1차 제출 dsp-v7 (sub-20261116)", short="dsp-v7", cfg="dsp_k", hid="dsp_k"),
    dict(label="gru_v5b (2차 출발점)", short="v5b", cfg="gru_v5b_off"),
    dict(label="gru_v8p2 (미분 PESQ 손실)", short="v8p2", cfg="gru_v8p2"),
    dict(label="gru_v8p2z3e (rms_norm + 증강)", short="z3e", cfg="gru_v8p2z3e"),
    dict(label="gru_v8p2zw80 (sub-20261129)", short="zw80", cfg="gru_v8p2zw80", hid="gru_v8p2zw80"),
    dict(label="gru_v8p2z11a (sub-20261203)", short="z11a", cfg=Z11A, hid=Z11A),
    dict(label="P1 (z11a + 후처리 필터)", short="P1", cfg="r2post_p1"),
    dict(label="P2 (sub-20261209, main.py)", short="P2", cfg="submission", method="p2_fusion", set_cfg=P2,
         hid="p2_fusion"),
]

# S1: promoted round-2 lineage (r2-prep promote merges). (short, hidden key, eval config, change)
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
    ("P2", "p2_fusion", P2, "z11a + MP-SENet DNS + ZipEnhancer → bin별 융합 + PESQ 학습 후처리 필터"),
]

# S2: experiments not adopted: (name, candidate config, reference config, splits, reason, doc).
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
    ("P1: z11a 출력에만 후처리 필터", "r2post_p1", Z11A, ("validation", "val_remix", "gen_unseen3_test", "gen_low"),
     "관문은 통과 (G_unseen3_test +0.036, z 6.0)했으나 P2가 모든 세트에서 더 높음", "docs/exp_r2_post.md"),
]

# F5: spectrogram files, fixed rule (chosen before looking at the pictures): per condition, the file with the median P2
# PESQ in its pool at the target SNR (nearest available SNR if none). (key, Korean title, set, noise categories, SNR dB)
F5_PICKS = [
    ("babble", "웅성거림 (babble, 실내 군중)", "gen_unseen3_test", {"Cafe", "Restaurant", "CrowdedIndoor"}, 0.0),
    ("broadband", "광대역 정상 잡음", "validation", {"broadband_noise"}, 0.0),
    ("impulsive", "충격성 잡음", "gen_unseen2_test",
     {"gun_shot", "dog_bark", "Gunshot_and_gunfire", "Knock", "Hammer"}, 0.0),
    ("low_snr", "낮은 SNR (-10 dB)", "gen_low", None, -10.0),
]
F5_RMS = 0.05  # display level (about -26 dBFS) applied to every signal before the STFT


# ------------------------------------------------------------------------------------------------------- helpers
def fmt(v, nd=4, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return NA
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def write_table(name: str, title: str, header: list[str], rows: list[list], notes: list[str]) -> None:
    with open(OUT / f"{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md += [""] + [f"- {n}" for n in notes]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def perfile_path(cfg: str, split: str) -> Path:
    return PERFILE / cfg / f"{split}.csv"


def require_perfile(cfgs: list[str]) -> None:
    """Fail loud: list every missing per-file CSV and stop before writing anything."""
    missing = [perfile_path(c, s) for c in cfgs for s in SETS if not perfile_path(c, s).is_file()]
    mans = [s for s in SETS if manifest(s) is None]
    if missing or mans:
        for p in missing:
            print(f"MISSING per-file CSV: {p.relative_to(REPO).as_posix()}", file=sys.stderr)
        for s in mans:
            print(f"MISSING manifest (samples.csv) for {s} under data/", file=sys.stderr)
        raise SystemExit(f"{len(missing)} per-file CSV(s) / {len(mans)} manifest(s) missing; copy "
                         "outputs/<config>/eval_<split>[_pred].csv to results/perfile/<config>/<split>.csv and commit")


_PF_CACHE: dict = {}


def per_file(cfg: str, split: str) -> pd.DataFrame:
    key = (cfg, split)
    if key not in _PF_CACHE:
        df = pd.read_csv(perfile_path(cfg, split))
        man = pd.read_csv(manifest(split), encoding="utf-8-sig")[["segment_id", "noise_collection", "noisy_path",
                                                                 "clean_path"]]
        df = df.merge(man, on="segment_id", how="left", validate="one_to_one")
        if df["noise_collection"].isna().any() or len(df) != len(man):
            raise SystemExit(f"{perfile_path(cfg, split)}: segment_ids do not match the {split} manifest")
        df["noisy_pesq"] = df["pesq"] - df["delta_pesq"]
        _PF_CACHE[key] = df
    return _PF_CACHE[key]


def paired(a: str, b: str, splits: list[str]) -> dict:
    """b - a per file over splits (concatenated): mean, z = mean / (sd / sqrt(n)), n, merged frame."""
    frames = []
    for s in splits:
        m = per_file(a, s)[["segment_id", "pesq"]].merge(per_file(b, s), on="segment_id", suffixes=("_a", ""),
                                                          validate="one_to_one")
        frames.append(m.assign(split=s))
    m = pd.concat(frames, ignore_index=True)
    d = m["pesq"] - m["pesq_a"]
    sd = d.std(ddof=1)
    return {"mean": d.mean(), "z": d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else math.nan, "n": len(d),
            "frame": m.assign(d=d)}


def check_rows(res: Results, cfg: str, warnings: list[str]) -> None:
    """Per-file CSV means must equal their clean experiments.csv rows (catches stale copies)."""
    for s in SETS:
        r = res.get(cfg, s)
        mean = per_file(cfg, s)["pesq"].mean()
        if r is None:
            warnings.append(f"{cfg} {SPLIT_KO[s]}: experiments.csv에 깨끗한 행 없음 (파일별 CSV 평균 {mean:.4f} 사용)")
        elif abs(r.pesq - mean) > 6e-5:
            raise SystemExit(f"{cfg} {s}: per-file mean {mean:.4f} != experiments.csv {r.pesq:.4f} ({r.hash})")


# ------------------------------------------------------------------------------------------------------- tables
def t1_entries(final: str | None, final_hid: str | None) -> list[dict]:
    ents = [dict(e) for e in T1_MODELS]
    if final:
        ents.append(dict(label=f"최종 모델 ({final})", short="최종", cfg=final, hid=final_hid, final=True))
    return ents


def resolve_t1(res: Results, ents: list[dict], hidden: dict) -> list[str]:
    missing = []
    for e in ents:
        e["row"] = None if e.get("ta") else res.get(e["cfg"], "validation", method=e.get("method"))
        if e.get("ta"):
            e.update(pesq=TA_EXAMPLE["pesq"], snr=TA_EXAMPLE["snr"])
        elif e["row"] is None:
            missing.append(f"T1 {e['label']}: validation 깨끗한 행 없음 (results/experiments.csv)")
            e.update(pesq=None, snr=None)
        else:
            e.update(pesq=e["row"].pesq, snr=e["row"].snr)
        h = hidden.get(e.get("hid") or "")
        e["hidden"] = h[1] if h else None
        sc = e.get("set_cfg", e.get("cfg"))
        g3 = res.get(sc, "gen_unseen3_test") if sc and not e.get("ta") else None
        e["g3"] = g3.pesq if g3 else None
    return missing


def table_t1(ents: list[dict]) -> list[str]:
    rows, missing = [], []
    for e in ents:
        if e.get("ta"):
            rows.append([e["label"], fmt(e["pesq"]), NA, NA, NA, NA, fmt(e["snr"], 2), "과제 공지"])
            missing.append(f"T1 {e['label']}: SNR별 PESQ 없음 (공지에 전체 평균만 있음)")
            continue
        r = e["row"]
        if r is None:
            rows.append([e["label"]] + [NA] * 6 + ["행 없음"])
            continue
        p = r.per_snr
        rows.append([e["label"], fmt(r.pesq), fmt(p.get(0)), fmt(p.get(5)), fmt(p.get(10)), fmt(p.get(15)),
                     fmt(r.snr, 2), f"{r.hash} ({r.config})"])
    write_table("T1_validation", "표 1. validation 비교 (164개 파일, PESQ-WB / 출력 SNR)",
                ["모델", "PESQ 전체", "PESQ 0 dB", "PESQ 5 dB", "PESQ 10 dB", "PESQ 15 dB", "SNR (dB)", "출처 (커밋, 설정)"],
                rows,
                ["출처: results/experiments.csv의 깨끗한 해시 행 (scripts/eval.py, 16-bit 출력). 조교 예시 모델은 과제 공지 값.",
                 "noisy 행은 잡음 입력 그대로 (passthrough)의 점수.",
                 "P2 행은 제출 경로 main.py 출력 (e2e (d), fresh venv torch 2.15.0). 표 2·3과 그림 4의 P2 값은 같은 모델의 "
                 "캐시 출력 (results/perfile/r2post_p2, validation 3.8437)으로, 16-bit 기록·torch 수치 차이 (1 LSB) 때문에 "
                 "0.0007 다름 (docs/exp_r2_post.md).",
                 "P1 행은 exp/r2-post의 -dirty 행을 커밋된 파일별 CSV로 깨끗한 커밋에서 다시 요약한 값 (eval.py --from-perfile, 값 동일).",
                 "2차 모델은 rms_norm 입력 정규화 후 출력 레벨을 되돌리지 않으므로 출력 SNR이 낮음 (PESQ만 목표)."])
    return missing


def table_t2(res: Results, hidden: dict, final: str | None) -> tuple[list[str], dict]:
    cols = [("gru_v8p2zw80", "gru_v8p2zw80", "zw80"), (Z11A, Z11A, "z11a"), (P2, "p2_fusion", "P2")]
    if final:
        cols.append((final, None, "최종"))
    rows, missing, stats = [], [], {}
    for s in SETS:
        n = len(per_file(Z11A, s))
        vals = []
        for cfg, _, short in cols:
            if cfg in (Z11A, P2, final):
                vals.append(per_file(cfg, s)["pesq"].mean())
            else:
                r = res.get(cfg, s)
                if r is None:
                    missing.append(f"T2 {short} {SPLIT_KO[s]}: 깨끗한 행 없음")
                vals.append(r.pesq if r else None)
        pr = paired(Z11A, P2, [s])
        stats[s] = pr
        row = [SPLIT_KO[s], n] + [fmt(v) for v in vals] + [fmt(pr["mean"], sign=True), fmt(pr["z"], 1)]
        if final:
            pf = paired(Z11A, final, [s])
            row += [fmt(pf["mean"], sign=True), fmt(pf["z"], 1)]
        rows.append(row)
    # pooled 4-set (the P2 / P3 gate's primary pooled set)
    pr = paired(Z11A, P2, POOL4)
    stats["pool4"] = pr
    pooled = []
    for cfg, _, short in cols:
        if cfg in (Z11A, P2, final):
            fr = pd.concat([per_file(cfg, s) for s in POOL4])
            pooled.append(fr["pesq"].mean())
        else:
            rs = [res.get(cfg, s) for s in POOL4]
            pooled.append(None if any(r is None for r in rs) else
                          sum(r.pesq * r.n for r in rs) / sum(r.n for r in rs))
    row = ["합산: G_unseen/2/3 + G_multi test", pr["n"]] + [fmt(v) for v in pooled] + [fmt(pr["mean"], sign=True),
                                                                                       fmt(pr["z"], 1)]
    if final:
        pf = paired(Z11A, final, POOL4)
        row += [fmt(pf["mean"], sign=True), fmt(pf["z"], 1)]
    rows.append(row)
    # hidden test (docs/leaderboard.md only)
    hv = []
    for cfg, hkey, short in cols:
        h = hidden.get(hkey or "")
        hv.append(h[1] if h else None)
        if not h or h[1] is None:
            missing.append(f"T2 숨겨진 테스트 {short}: docs/leaderboard.md Calibration 표에 없음")
    d = hv[2] - hv[1] if hv[1] is not None and hv[2] is not None else None
    row = ["숨겨진 테스트 (리더보드)", 483] + [fmt(v) for v in hv] + [fmt(d, sign=True), NA]
    if final:
        row += [fmt(hv[3] - hv[1], sign=True) if hv[3] is not None and hv[1] is not None else NA, NA]
    rows.append(row)
    header = ["세트", "파일 수"] + [c[2] for c in cols] + ["P2 − z11a (대응)", "z"]
    if final:
        header += ["최종 − z11a (대응)", "z (최종)"]
    write_table("T2_generalization", "표 2. 일반화 세트와 숨겨진 테스트 (PESQ-WB)", header, rows,
                ["z11a·P2(·최종) 값: 커밋된 파일별 CSV (results/perfile/<config>/<split>.csv)의 평균 = experiments.csv의 "
                 "깨끗한 행 (스크립트가 일치 확인). zw80: results/experiments.csv의 깨끗한 행.",
                 "대응 차이: 같은 파일끼리 PESQ 차의 평균, z = 평균 / (표준편차 / √n).",
                 "합산 행: P2 관문의 주 기준 세트 (G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test, 1148개).",
                 "G_unseen / G_unseen2 / G_unseen3: 학습에 없는 잡음 녹음 (각각 MUSAN·ESC-50·DEMAND / FSD50K·UrbanSound8K·WHAM! / "
                 "CochlScene·TAU), SNR -5/0/5/10 dB. G_multi: 두 잡음 0 dB. G_low: validation 잡음을 -5/-10 dB로 다시 섞음.",
                 "숨겨진 테스트 점수는 docs/leaderboard.md의 Calibration 표에서만 읽음 (z 없음: 파일별 점수 비공개)."])
    return missing, stats


def table_t3() -> None:
    corp, cat_frames = [], []
    for s in SETS:
        m = paired(Z11A, P2, [s])["frame"]
        for col, g in m.groupby("noise_collection"):
            name = " + ".join(CORPUS_KO.get(c, c) for c in str(col).split("+"))
            corp.append([SPLIT_KO[s], name, len(g), fmt(g["noisy_pesq"].mean(), 3), fmt(g["pesq_a"].mean(), 3),
                         fmt(g["pesq"].mean(), 3), fmt(g["d"].mean(), 3, sign=True), f"{(g['d'] < 0).mean() * 100:.0f}%"])
        cat_frames.append(m)
    write_table("T3a_corpus_p2", "표 3a. P2: 세트·잡음 코퍼스별 PESQ-WB (z11a 대비)",
                ["세트", "잡음 코퍼스", "파일 수", "noisy", "z11a", "P2", "P2 − z11a", "P2 < z11a 비율"], corp,
                ["출처: results/perfile/{gru_v8p2z11a,r2post_p2}/<split>.csv + 각 세트 samples.csv의 noise_collection.",
                 "G_multi는 두 코퍼스를 같은 전력으로 합친 0 dB 혼합."])
    allc = pd.concat(cat_frames)
    allc = allc[~allc["split"].eq("gen_multi_test")]
    agg = (allc.groupby(["split", "noise_collection", "noise_category"])
           .agg(n=("pesq", "size"), noisy=("noisy_pesq", "mean"), z=("pesq_a", "mean"), p=("pesq", "mean"),
                d=("d", "mean")).reset_index())
    agg = agg[agg["n"] >= 8].sort_values(["p", "split", "noise_category"])
    unseen = agg[agg["split"].str.startswith("gen_unseen")].head(10).assign(group="unseen 잡음 (하위 10)")
    low = agg[agg["split"].eq("gen_low")].head(5).assign(group="G_low (하위 5)")
    seen = agg[agg["split"].isin(["validation", "val_remix"])].head(3).assign(group="validation·val_remix (하위 3)")
    rows = [[r.group, SPLIT_KO[r.split], CORPUS_KO.get(r.noise_collection, r.noise_collection), r.noise_category,
             int(r.n), fmt(r.noisy, 3), fmt(r.z, 3), fmt(r.p, 3), fmt(r.d, 3, sign=True)]
            for r in pd.concat([unseen, low, seen]).itertuples()]
    write_table("T3b_weakest_p2", "표 3b. P2: PESQ가 가장 낮은 잡음 유형 (파일 8개 이상)",
                ["구분", "세트", "코퍼스", "잡음 유형", "파일 수", "noisy", "z11a", "P2", "P2 − z11a"], rows,
                ["unseen 잡음 = G_unseen / G_unseen2 / G_unseen3 test. WHAM!의 loc* 는 녹음 장소 (카페·식당·바 babble).",
                 "G_multi_test는 유형 조합이 많아 제외 (표 3a 참고)."])
    share = []
    for s in SETS:
        m = paired(Z11A, P2, [s])["frame"]
        below = m[m["d"] < 0]
        share.append([SPLIT_KO[s], len(m), len(below), f"{len(below) / len(m) * 100:.1f}%",
                      fmt(below["d"].mean(), 3, sign=True) if len(below) else NA,
                      fmt(m["d"].min(), 3, sign=True), fmt(m["d"].median(), 3, sign=True)])
    write_table("T3c_p2_below_z11a", "표 3c. P2가 z11a보다 낮은 파일의 비율 (세트별)",
                ["세트", "파일 수", "P2 < z11a 파일 수", "비율", "그 파일들의 평균 차이", "최대 하락", "차이 중앙값"], share,
                ["같은 파일의 PESQ 비교 (results/perfile/{gru_v8p2z11a,r2post_p2}/<split>.csv)."])
    full = pd.concat([paired(Z11A, P2, [s])["frame"] for s in SETS], ignore_index=True)

    def file_rows(df):
        return [[SPLIT_KO[r.split], r.segment_id, CORPUS_KO.get(r.noise_collection, r.noise_collection),
                 r.noise_category, f"{r.target_snr_db:g}", fmt(r.noisy_pesq, 3), fmt(r.pesq_a, 3), fmt(r.pesq, 3),
                 fmt(r.d, 3, sign=True)] for r in df.itertuples()]

    hdr = ["세트", "segment_id", "코퍼스", "잡음 유형", "입력 SNR (dB)", "noisy", "z11a", "P2", "P2 − z11a"]
    write_table("T3d_worst_p2", "표 3d. P2 PESQ가 가장 낮은 5개 파일 (7개 세트 전체)", hdr,
                file_rows(full.sort_values(["pesq", "segment_id"]).head(5)),
                ["7개 세트 = validation, val_remix, G_unseen/2/3_test, G_multi_test, G_low (합계 2,132개 파일)."])
    write_table("T3e_largest_drop_p2", "표 3e. z11a 대비 P2 하락이 가장 큰 5개 파일 (7개 세트 전체)", hdr,
                file_rows(full.sort_values(["d", "segment_id"]).head(5)),
                ["P2의 bin별 융합은 후보마다 자기 위상을 유지하므로 같은 bin에서 위상이 상쇄될 수 있음 (docs/exp_r2_post.md 설계 위험)."])


def table_s1(res: Results, hidden: dict) -> None:
    sets = ["validation", "val_remix", "gen_unseen_test", "gen_unseen2_test", "gen_unseen3_test", "gen_multi_test",
            "gen_low"]
    rows = []
    for short, hkey, cfg, change in LINEAGE:
        vals = {s: res.get(cfg, s) for s in sets}
        h = hidden.get(hkey)
        hid = NA if h is None else (f"{h[1]:.4f} ({h[0]})" if h[1] is not None else f"대기 ({h[0]})")
        rows.append([short, change] + [fmt(vals[s].pesq) if vals[s] else NA for s in sets]
                    + [fmt(vals["validation"].snr, 2) if vals["validation"] else NA, hid])
    write_table("S1_lineage", "부록 표 S1. 2차 채택 모델 계보 (PESQ-WB)",
                ["단계", "변경 내용", "validation", "val_remix", "G_unseen_test", "G_unseen2_test", "G_unseen3_test",
                 "G_multi_test", "G_low", "validation SNR (dB)", "숨겨진 테스트"], rows,
                ["출처: results/experiments.csv (깨끗한 해시 행); 숨겨진 테스트는 docs/leaderboard.md Calibration 표.",
                 "— = 해당 세트를 평가하지 않음 (G_unseen2는 z9b부터, G_unseen3는 z11a 무렵부터 만들어짐).",
                 "P2 행의 validation은 캐시 출력 평가 (3.8437); 제출 경로 main.py는 3.8430 (표 1)."])


def table_s2(res: Results) -> list[str]:
    rows, missing = [], []
    for name, cand, ref, splits, reason, doc in NOT_ADOPTED:
        deltas = []
        for s in splits:
            a, b = res.get(cand, s), res.get(ref, s)
            if a is None or b is None:
                missing.append(f"S2 {name}: {s} 행 없음 ({cand if a is None else ref})")
                continue
            deltas.append(f"{SPLIT_KO.get(s, s)} {a.pesq - b.pesq:+.4f}")
        rows.append([name, ref or NA, "; ".join(deltas) if deltas else "eval.py 행 없음 (사유 참고)", reason, doc])
    write_table("S2_not_adopted", "부록 표 S2. 채택하지 않은 실험 (기준 모델 대비 PESQ 차이)",
                ["실험", "기준 모델", "측정 차이 (후보 - 기준)", "채택하지 않은 이유", "근거 문서"], rows,
                ["차이는 results/experiments.csv의 두 eval.py 평균의 차 (비대응); 이유에 적힌 z는 문서의 paired 분석 값.",
                 "기준 모델 = 당시의 제출 후보 (실험 시점 기준)."])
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


def _box(ax, x, y, w, h, text, fc="#f4f7fb", ec=C1, size=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, weight=weight, linespacing=1.35)


def _arrow(ax, p, q, color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.1))


def count_params(path: Path) -> int | None:
    import torch

    if not path.is_file():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck
    if isinstance(ck, dict):
        for k in ("model_state", "state", "state_dict"):
            if isinstance(ck.get(k), dict):
                sd = ck[k]
                break
    return sum(v.numel() for k, v in sd.items() if hasattr(v, "numel") and v.is_floating_point()
               and not any(b in k for b in ("running_", "num_batches", "feat_mean", "feat_std", "window")))


def p2_timing() -> tuple[dict | None, str]:
    text, src = read_text("docs/exp_r2_post.md")
    m = re.search(r"\(d\) per file: MP-SENet ([\d.]+) s, ZipEnhancer ([\d.]+) s,\s+z11a ([\d.]+) s, post-filter "
                  r"([\d.]+) s, overall ([\d.]+) s/file \(model load ([\d.]+) s", text or "")
    if not m:
        return None, src
    k = ("mpsenet", "zip", "z11a", "post", "total", "load")
    return dict(zip(k, map(float, m.groups()))), src


def fig_f1() -> list[str]:
    import yaml

    missing = []
    cfg = yaml.safe_load((REPO / "configs/post/p2_fusion.yaml").read_text(encoding="utf-8"))["params"]
    pf_src = (REPO / "src/nrc/models/postfilt.py").read_text(encoding="utf-8")
    nfft, hop = map(int, re.search(r"^N_FFT, HOP = (\d+), (\d+)", pf_src, re.M).groups())
    n = {k: count_params(REPO / cfg[w]) for k, w in (("z11a", "weights"), ("mpsenet", "mpsenet_weights"),
                                                     ("zip", "zip_weights"), ("post", "post_weights"))}
    for k, v in n.items():
        if v is None:
            missing.append(f"F1: {k} 가중치 파일 없음 (파라미터 수 —)")
    tm, tsrc = p2_timing()
    if tm is None:
        missing.append(f"F1: CPU 시간을 {tsrc}에서 읽지 못함")
        tm = {}

    def pn(k):
        return f"{n[k]:,}" if n.get(k) else NA

    def ts(k):
        return f"{tm[k]:.2f} s" if k in tm else NA

    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    _box(ax, 1.0, 2.9, 1.6, 1.0, "입력 WAV\n16 kHz 모노\n(48000 샘플)")
    _box(ax, 3.0, 2.9, 1.7, 1.0, f"rms_norm\nx · {cfg['target_rms']:.4f} / rms(x)")
    _arrow(ax, (1.82, 2.9), (2.13, 2.9))
    branches = [(4.45, "gru_v8p2z11a (자체 학습)\nConv2d + BiGRU 극좌표 마스크\n"
                       f"{pn('z11a')} 파라미터 · {ts('z11a')}", C1, "#f4f7fb"),
                (2.9, "MP-SENet DNS (사전학습, MIT)\n크기·위상 병렬 추정\n"
                      f"{pn('mpsenet')} 파라미터 · {ts('mpsenet')}", C4, "#f5f2fd"),
                (1.35, "ZipEnhancer 16k (사전학습, Apache-2.0)\nZipformer 기반 이중 경로\n"
                       f"{pn('zip')} 파라미터 · {ts('zip')}", C4, "#f5f2fd")]
    for y, t, ec, fc in branches:
        _box(ax, 5.75, y, 2.75, 1.15, t, fc=fc, ec=ec, size=8)
        _arrow(ax, (3.87, 2.9), (4.36, y))
    _box(ax, 8.55, 2.9, 2.1, 1.5, f"STFT (n_fft {nfft}, hop {hop})\n후보별 크기 기준\nLS 이득 맞춤 a_k\n(외부 출력 16-bit 양자화)",
         fc="#fff6ef", ec=C2, size=8)
    for y, *_ in branches:
        _arrow(ax, (7.14, y), (7.49, 2.9 + (y - 2.9) * 0.35))
    _box(ax, 10.85, 3.75, 2.0, 1.15, "bin별 softmax 융합\nw_k(t,f), 3개 후보\n(각 후보의 위상 유지)", fc="#fff6ef", ec=C2,
         size=8)
    _box(ax, 10.85, 2.05, 2.0, 1.25, f"후처리 이득 2σ(g)\nCNN 48ch, 팽창 잔차 8층\n{pn('post')} 파라미터\n{ts('post')}",
         fc="#fff6ef", ec=C2, size=8)
    _arrow(ax, (9.62, 3.2), (9.83, 3.6))
    _arrow(ax, (10.85, 3.16), (10.85, 2.7))
    _box(ax, 13.35, 2.9, 2.2, 1.5, "iSTFT\n→ z11a 출력 레벨로 맞춤\n→ 16-bit PCM WAV\n(같은 이름·길이·sr)", fc="#eef7f3",
         ec=C3, size=8)
    _arrow(ax, (11.87, 2.05), (12.23, 2.7))
    ax.text(0.15, 5.35, "P2 추론 흐름 (main.py, sub-20261209, CPU)", fontsize=11.5, color=INK, weight="bold")
    total = n["z11a"] + n["mpsenet"] + n["zip"] + n["post"] if all(n.values()) else None
    foot = (f"파일당 CPU {ts('total')} (MP-SENet {ts('mpsenet')} + ZipEnhancer {ts('zip')} + z11a {ts('z11a')} + 후처리 "
            f"{ts('post')}; 모델 불러오기 {tm.get('load', NA)} s, i5-1240P 4스레드, {tsrc.split(' ')[0]})   "
            f"전체 파라미터 {f'{total:,}' if total else NA}")
    ax.text(0.15, 0.3, foot, fontsize=8.5, color=INK2)
    ax.text(0.15, 0.0, f"대체 경로: 입력이 {cfg['max_seconds']:g} s보다 길거나 무음이면 z11a 출력만 사용 "
                       "(main.py --z11a-only도 같은 경로).", fontsize=8.5, color=INK2)
    fig.savefig(OUT / "F1_p2_flow.png", bbox_inches="tight")
    plt.close(fig)
    return missing


def fig_f2(ents: list[dict]) -> list[str]:
    hist = [e for e in ents if not e.get("ta") and e["short"] != "noisy"]
    x = list(range(len(hist)))
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    series = (("pesq", "validation", C1, "o", "-"), ("g3", "G_unseen3_test (unseen 잡음)", C2, "s", "--"),
              ("hidden", "숨겨진 테스트 (리더보드)", INK, "*", ":"))
    for key, label, c, mk, ls in series:
        ys = [math.nan if e.get(key) is None else e[key] for e in hist]
        ax.plot(x, ys, color=c, ls=ls, lw=1.8 if key != "hidden" else 1.2, marker=mk, ms=13 if mk == "*" else 7,
                markeredgecolor="white", markeredgewidth=1.0, label=label, zorder=3)
        for i, y in zip(x, ys):
            if not math.isnan(y) and (key != "pesq" or i >= len(hist) - 4 or i == 0):
                dy = {"pesq": -15 if i == 0 else 9, "g3": -14, "hidden": 9}[key]
                ax.annotate(f"{y:.3f}", (i, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.5,
                            color=c if key != "hidden" else INK)
    ax.set_xticks(x, [e["short"] for e in hist], fontsize=9)
    ax.set_ylabel("PESQ-WB")
    ax.set_xlabel("모델 (왼쪽 → 오른쪽: 개발 순서; 선이 끊긴 곳은 측정하지 않은 단계)")
    ax.set_title("점수 이력: validation, G_unseen3_test, 숨겨진 테스트", loc="left", fontsize=11, weight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(OUT / "F2_score_history.png", bbox_inches="tight")
    plt.close(fig)
    return [f"F2 {e['short']}: G_unseen3_test 행 없음" for e in hist if e.get("g3") is None]


def fig_f3(ents: list[dict]) -> None:
    pts = [e for e in ents if e.get("pesq") is not None and e.get("snr") is not None]
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.1, 1]})

    def style(e):
        if e["short"] == "P2":
            return dict(color=C2, marker="*", s=230, label="P2 (제출)")
        if e["short"] == "P1":
            return dict(color=C4, marker="D", s=70, label="P1")
        if e.get("final"):
            return dict(color=C3, marker="P", s=110, label="최종 모델")
        if e.get("ta"):
            return dict(color=C3, marker="s", s=60, label="조교 예시 모델")
        if e["short"] == "noisy":
            return dict(color=MUTED, marker="X", s=70, label="잡음 입력")
        if e["short"] == "dsp-v7":
            return dict(color=INK2, marker="v", s=70, label="1차 dsp-v7")
        return dict(color=C1, marker="o", s=55, label="2차 GRU 모델")

    seen = set()
    for a in (ax, zx):
        for e in pts:
            st = style(e)
            lab = st.pop("label")
            a.scatter([e["snr"]], [e["pesq"]], edgecolors="white", linewidths=0.8, zorder=3,
                      label=lab if (a is ax and lab not in seen) else None, **st)
            if a is ax:
                seen.add(lab)
    for e in pts:
        if e["snr"] >= 3:
            ax.annotate(e["short"], (e["snr"], e["pesq"]), xytext=(7, -3), textcoords="offset points", fontsize=8)
    zoom = [e for e in pts if e["snr"] < 3]
    if zoom:
        xs, ys = [e["snr"] for e in zoom], [e["pesq"] for e in zoom]
        x0, x1, y0, y1 = min(xs) - 0.5, max(xs) + 0.5, min(ys) - 0.03, max(ys) + 0.03
        zx.set_xlim(x0, x1)
        zx.set_ylim(y0, y1)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.8, ls="--"))
        for k, e in enumerate(sorted(zoom, key=lambda q: q["pesq"])):
            right = k % 2 == 0  # alternate sides so neighbours (z11a / P1) do not collide
            zx.annotate(f"{e['short']} {e['pesq']:.3f}", (e["snr"], e["pesq"]), xytext=(9 if right else -9, -3),
                        textcoords="offset points", fontsize=8, ha="left" if right else "right", va="center")
    ax.set_xlabel("validation 출력 SNR (dB)")
    zx.set_xlabel("validation 출력 SNR (dB)")
    ax.set_ylabel("validation PESQ-WB")
    ax.set_title("전체", loc="left", fontsize=10, weight="bold")
    zx.set_title("확대: rms_norm 모델 (점선 상자)", loc="left", fontsize=10, weight="bold")
    ax.legend(loc="lower left", fontsize=8)
    fig.suptitle("PESQ와 출력 SNR (validation): P1·P2는 SNR을 유지한 채 PESQ만 올림", x=0.01, ha="left", fontsize=11,
                 weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F3_pesq_vs_snr.png", bbox_inches="tight")
    plt.close(fig)


def fig_f4(final: str | None) -> None:
    models = [(Z11A, "z11a", C1, "o", "-"), (P2, "P2", C2, "s", "--")]
    if final:
        models.append((final, "최종", C3, "^", ":"))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    line_axes = list(axes.flat)[:len(SETS)]
    for ax, s in zip(line_axes, SETS):
        for cfg, label, c, mk, ls in models:
            g = per_file(cfg, s).groupby("target_snr_db")["pesq"].mean()
            ax.plot(g.index, g.values, color=c, marker=mk, ls=ls, lw=1.8, ms=6.5, markeredgecolor="white",
                    markeredgewidth=1.0, label=label)
        ax.set_xticks(list(g.index), [f"{v:g}" for v in g.index])
        if len(g) == 1:
            ax.set_xlim(g.index[0] - 5, g.index[0] + 5)
        ax.set_title(f"{SPLIT_KO[s]} (n={len(per_file(Z11A, s))})", loc="left", fontsize=9.5, weight="bold")
        ax.set_xlabel("입력 SNR (dB)", fontsize=8.5)
    lo = min(a.get_ylim()[0] for a in line_axes)
    hi = max(a.get_ylim()[1] for a in line_axes)
    for a in line_axes:
        a.set_ylim(lo, hi)  # same PESQ scale in every set panel
    axes[0, 0].set_ylabel("PESQ-WB")
    axes[1, 0].set_ylabel("PESQ-WB")
    # last panel: mean paired difference per set
    bx = axes.flat[7]
    ds = [paired(Z11A, P2, [s])["mean"] for s in SETS]
    bx.barh(range(len(SETS)), ds, color=C2, height=0.6, hatch="//", edgecolor="white")
    bx.set_yticks(range(len(SETS)), [SPLIT_KO[s] for s in SETS], fontsize=8)
    bx.tick_params(axis="y", labelleft=True)
    bx.invert_yaxis()
    for i, d in enumerate(ds):
        bx.text(d + 0.005, i, f"{d:+.3f}", va="center", fontsize=7.5)
    bx.set_xlim(0, max(ds) * 1.3)
    bx.set_xlabel("P2 - z11a (같은 파일 평균)", fontsize=8.5)
    bx.set_title("세트별 대응 차이", loc="left", fontsize=9.5, weight="bold")
    axes[0, 0].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("입력 SNR별 PESQ-WB: z11a 대비 P2 (세트별)", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "F4_pesq_by_snr.png", bbox_inches="tight")
    plt.close(fig)


def _find_wav(root: Path, name: str) -> Path | None:
    hits = [p for p in root.rglob(name)] if root.is_dir() else []
    return hits[0] if len(hits) == 1 else None


def _data_path(split: str, rel: str) -> Path:
    """Manifest paths are relative to the split folder (val_remix, gen) or to the data root (validation)."""
    base = manifest(split).parent
    for root in (base, base.parent):
        if (root / rel).is_file():
            return root / rel
    return base / rel


def fig_f5() -> list[str]:
    import soundfile as sf
    from scipy.signal import stft

    picks, missing = [], []
    for key, title, s, cats, snr in F5_PICKS:
        m = paired(Z11A, P2, [s])["frame"]
        pool = m if cats is None else m[m["noise_category"].isin(cats)]
        if pool.empty:
            raise SystemExit(f"F5 {key}: no file of {sorted(cats)} in {s}")
        snrs = pool["target_snr_db"].unique()
        use = min(snrs, key=lambda v: (abs(v - snr), v))
        pool = pool[pool["target_snr_db"].eq(use)].sort_values(["pesq", "segment_id"]).reset_index(drop=True)
        r = pool.iloc[(len(pool) - 1) // 2]  # median P2 PESQ (lower median)
        name = Path(r.noisy_path).name
        paths = {"noisy": _data_path(s, r.noisy_path), "clean": _data_path(s, r.clean_path),
                 "z11a": _find_wav(REPO / "outputs" / Z11A / s, name), "P2": _find_wav(REPO / "outputs" / P2 / s, name)}
        for k, p in paths.items():
            if p is None or not Path(p).is_file():
                raise SystemExit(f"F5 {key}: audio for {k} ({name}) not found (outputs/{Z11A}/{s}, outputs/{P2}/{s})")
        picks.append(dict(key=key, title=title, split=s, r=r, pool=len(pool), snr=use, paths=paths))

    variants = [("noisy", "잡음 입력", "noisy_pesq"), ("clean", "깨끗한 음성 (기준)", None), ("z11a", "z11a", "pesq_a"),
                ("P2", "P2", "pesq")]
    specs = []
    for p in picks:
        row = []
        for v, *_ in variants:
            y, sr = sf.read(p["paths"][v], dtype="float64")
            y = y * (F5_RMS / max(np.sqrt(np.mean(y ** 2)), 1e-12))  # same RMS for every signal (PESQ also level-aligns)
            f, t, Z = stft(y, fs=sr, window="hann", nperseg=512, noverlap=384, boundary=None)
            row.append((f, t, 20 * np.log10(np.abs(Z) + 1e-10)))
        specs.append(row)
    vmax = max(np.percentile(S, 99.5) for row in specs for *_, S in row)
    vmin = vmax - 80
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 3.0 * len(picks)), sharex=True, sharey=True,
                             layout="constrained")
    for i, (k, p, row) in enumerate(zip(range(len(picks)), picks, specs)):
        for j, ((v, vko, col), (f, t, S)) in enumerate(zip(variants, row)):
            ax = axes[i, j]
            im = ax.pcolormesh(t, f / 1000, S, vmin=vmin, vmax=vmax, cmap="magma", shading="auto", rasterized=True)
            ax.grid(False)
            sub = "기준" if col is None else f"PESQ {p['r'][col]:.2f}"
            ax.set_title((f"[{k + 1}] {p['title']}\n" if j == 0 else "\n") + f"{vko} · {sub}", loc="left",
                         fontsize=9)
            if j == 0:
                ax.set_ylabel("주파수 (kHz)", fontsize=8.5)
            if i == len(picks) - 1:
                ax.set_xlabel("시간 (s)", fontsize=8.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label(f"크기 (dB; 각 신호 RMS를 {20 * np.log10(F5_RMS):.0f} dBFS로 맞춘 뒤, 모든 그림 같은 눈금)", fontsize=8.5)
    fig.suptitle("스펙트로그램: 잡음 입력 / 깨끗한 음성 / z11a / P2 (STFT 512점 Hann, hop 128)", x=0.01, ha="left",
                 fontsize=11, weight="bold")
    fig.savefig(OUT / "F5_spectrograms.png", bbox_inches="tight")
    plt.close(fig)

    # listening pack (git-ignored): the same files, plus an index
    LISTEN.mkdir(parents=True, exist_ok=True)
    for old in list(LISTEN.glob("*.wav")) + list(LISTEN.glob("index.md")):
        old.unlink()
    idx = ["# 청취 자료 (r2_final, 그림 5와 같은 파일)", "",
           "make_assets.py가 생성 (git 미포함). 선택 규칙: 조건별 후보 중 목표 SNR에서 P2 PESQ 중앙값 파일 (그림을 보기 전에 정함).",
           "z11a·P2 출력은 rms_norm 레벨이라 잡음 입력·깨끗한 음성보다 클 수 있음.", "",
           "| 번호 | 조건 | 세트 | segment_id | 코퍼스 / 유형 | SNR (dB) | 후보 수 | PESQ noisy | z11a | P2 | 파일 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines = []
    for k, p in enumerate(picks, 1):
        files = []
        for v, *_ in variants:
            dst = LISTEN / f"{k:02d}_{p['key']}_{v.lower()}.wav"
            shutil.copyfile(p["paths"][v], dst)
            files.append(dst.name)
        r = p["r"]
        idx.append(f"| {k:02d} | {p['title']} | {SPLIT_KO[p['split']]} | {r.segment_id} | "
                   f"{CORPUS_KO.get(r.noise_collection, r.noise_collection)} / {r.noise_category} | {p['snr']:g} | "
                   f"{p['pool']} | {r.noisy_pesq:.3f} | {r.pesq_a:.3f} | {r.pesq:.3f} | {', '.join(files)} |")
        lines.append(f"{k:02d} {p['key']}: {SPLIT_KO[p['split']]} {r.segment_id} ({r.noise_category}, {p['snr']:g} dB) "
                     f"noisy {r.noisy_pesq:.2f} / z11a {r.pesq_a:.2f} / P2 {r.pesq:.2f}")
    (LISTEN / "index.md").write_text("\n".join(idx) + "\n", encoding="utf-8")
    (OUT / "F5_files.md").write_text("# 그림 5 파일 (선택 규칙: 조건별 목표 SNR에서 P2 PESQ 중앙값)\n\n"
                                     + "\n".join(f"- {ln}" for ln in lines) + "\n", encoding="utf-8")
    return missing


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


def fig_s3(weights: Path) -> list[str]:
    if not weights.is_file():
        return [f"S3: {weights.relative_to(REPO)} 없음"]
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
             ec=C2 if head else (C3 if last else C1), size=9)
        ax.text(7.0, y, shape, va="center", fontsize=9, color=INK)
        if n and not last:
            pre = "Conv 2층 합 " if name.startswith("Conv2d") else ""
            ax.text(9.95, y, f"{pre}{n:,}", va="center", ha="right", fontsize=9, color=INK2)
        if 0 < i <= 6:
            _arrow(ax, (3.6, y + 0.64), (3.6, y + 0.36))
        if head and i == 7:
            ax.text(7.0, y + 0.5, "세 헤드는 BiGRU 출력에 병렬 적용 → M = m·g·exp(jφ)", va="center", fontsize=8,
                    color=INK2)
    ax.text(7.0, len(layers) + 0.35, "출력 텐서 크기", fontsize=9, color=INK2)
    ax.text(9.95, len(layers) + 0.35, "파라미터 수", fontsize=9, color=INK2, ha="right")
    ax.text(0.4, len(layers) + 0.35, f"P2의 z11a 가지 구조 ({weights.stem})", fontsize=11, weight="bold", color=INK)
    fig.savefig(OUT / "S3_z11a_model.png", bbox_inches="tight")
    plt.close(fig)
    return []


# ------------------------------------------------------------------------------------------------------- README
README = """# 최종 보고서 자료 (표·그림, P2 제출 기준)

생성: `conda run -n nrc python scripts/report/make_assets.py{final_arg}` (다시 실행하면 이 폴더를 전부 새로 씀).
최종 모델이 정해지면 `--final <eval 설정 이름>` (필요하면 `--final-hidden-key <Calibration 표의 모델 이름>`)으로 표 1·2, 그림 2·3·4에 추가됩니다.
이번 생성: {final_desc}

## 입력 (숫자는 아래에서만 읽음)
- `results/experiments.csv`: 깨끗한 해시 행만 (읽은 곳: {sources}).
- 파일별 CSV (커밋됨): {perfile}. 하나라도 없으면 아무것도 쓰지 않고 없는 파일 목록을 출력한 뒤 종료 (exit 1).
- 숨겨진 테스트 점수: `docs/leaderboard.md`의 Calibration 표만 ({hidden}).
- P2 CPU 시간: `docs/exp_r2_post.md`의 e2e (d) 측정; 파라미터 수: `weights/*.pt` (torch.load weights_only=True).
- 그림 5 오디오: `data/` (잡음 입력·깨끗한 음성), `outputs/gru_v8p2z11a/<split>/`, `outputs/r2post_p2/<split>/` (캐시된 16-bit 출력, git 미포함); 제목의 PESQ는 커밋된 파일별 CSV 값.
- 그림: matplotlib, 300 dpi, 글꼴 {font}, 색맹 안전 팔레트 (dataviz 기본 팔레트 1-4번 슬롯) + 마커·선 모양 이중 부호화.

## 자료 목록
| 자료 | 파일 | 보고서 절 (docs/final_report/outline.md) |
|---|---|---|
| 표 1 validation 비교 (noisy, 조교 예시, dsp-v7, v5b, v8p2, z3e, zw80, z11a, P1, P2{plus_final}) | T1_validation.md / .csv | {sec_result} |
| 표 2 일반화 세트 + 숨겨진 테스트 (zw80 / z11a / P2{plus_final}, P2 − z11a 대응 차이·z) | T2_generalization.md / .csv | {sec_result} |
| 표 3a P2 세트·코퍼스별 | T3a_corpus_p2.md / .csv | {sec_result} |
| 표 3b P2 약한 잡음 유형 (8개 이상) | T3b_weakest_p2.md / .csv | {sec_analysis} |
| 표 3c P2 < z11a 파일 비율 (세트별) | T3c_p2_below_z11a.md / .csv | {sec_analysis} |
| 표 3d P2 최저 5개 파일, 표 3e z11a 대비 최대 하락 5개 | T3d_worst_p2.md, T3e_largest_drop_p2.md (+ .csv) | {sec_analysis} |
| 그림 1 P2 추론 흐름 (파라미터 수, 파일당 CPU 시간) | F1_p2_flow.png | {sec_algo} |
| 그림 2 점수 이력 (validation, G_unseen3_test, 숨겨진 테스트) | F2_score_history.png | {sec_progress} |
| 그림 3 PESQ vs 출력 SNR (P1·P2 강조) | F3_pesq_vs_snr.png | {sec_result} |
| 그림 4 입력 SNR별 PESQ, z11a vs P2 (세트별) | F4_pesq_by_snr.png | {sec_result} |
| 그림 5 스펙트로그램 4개 파일 (babble / 광대역 / 충격성 / 낮은 SNR) | F5_spectrograms.png, 파일 목록 F5_files.md | {sec_analysis} |
| 청취 자료 (git 미포함) | listening/r2_final/index.md + WAV 16개 | {sec_analysis} |
| 부록 S1 2차 채택 계보 | S1_lineage.md / .csv | {sec_progress} |
| 부록 S2 채택하지 않은 실험 | S2_not_adopted.md / .csv | {sec_progress} |
| 부록 S3 z11a 가지 구조 (층 크기·파라미터) | S3_z11a_model.png | {sec_algo} |

## 채우지 못한 값 / 확인할 점
{missing}
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", nargs="*", default=list(DEFAULT_REFS))
    ap.add_argument("--final", default=None, help="eval config of the final model (needs results/perfile/<config>/)")
    ap.add_argument("--final-hidden-key", default=None,
                    help="model name of the final model in the docs/leaderboard.md Calibration table")
    args = ap.parse_args(argv)
    need = [Z11A, P2] + ([args.final] if args.final else [])
    require_perfile(need)  # fail loud before touching the output folder

    res = Results(tuple(args.refs))
    lb, _ = read_text("docs/leaderboard.md")
    subs, _ = read_text("docs/submissions.md")
    hidden = hidden_scores(lb or "", subs or "")
    warnings: list[str] = []
    for c in need:
        check_rows(res, c, warnings)
    font = setup_fonts()

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.suffix in (".png", ".csv", ".md"):
            old.unlink()
    ents = t1_entries(args.final, args.final_hidden_key)
    missing = resolve_t1(res, ents, hidden)
    missing += table_t1(ents)
    m2, stats = table_t2(res, hidden, args.final)
    missing += m2
    table_t3()
    table_s1(res, hidden)
    missing += table_s2(res)
    missing += fig_f1() + fig_f2(ents)
    fig_f3(ents)
    fig_f4(args.final)
    missing += fig_f5() + fig_s3(REPO / "weights/gru_v8p2z11a.pt")
    missing += warnings
    missing.append("P1 (r2post_p1) G_unseen_test / G_unseen2_test: exp/r2-post의 -dirty 행만 있음 (이 브랜치 eval.py는 "
                   "gen 세트 --from-perfile 미지원); 이 자료에는 쓰지 않음")
    missing.append("보고서 절 이름: 과제 공지의 5개 절이 저장소에 없음 -> 자료 목록의 절 열은 현재 outline.md 기준")

    sec = dict(sec_progress="2. 회차별 진행 과정", sec_algo="3. 알고리즘", sec_result="5. 결과",
               sec_analysis="6. 스펙트로그램과 청취 분석, 7. 한계")
    hid_desc = ", ".join(f"{k} {v[1]:.4f} ({v[0]})" for k, v in hidden.items() if v[1] is not None)
    (OUT / "README.md").write_text(README.format(
        final_arg=f" --final {args.final}" if args.final else "",
        final_desc=f"최종 모델 = `{args.final}`" if args.final else "최종 모델 없음 (P2까지)",
        plus_final=", 최종" if args.final else "",
        sources=", ".join(res.sources), perfile=", ".join(f"`results/perfile/{c}/<split>.csv`" for c in need)
        + " (split = " + ", ".join(SETS) + ")",
        hidden=hid_desc, font=font, missing="\n".join(f"- {m}" for m in missing) or "- 없음", **sec),
        encoding="utf-8")
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT.relative_to(REPO).as_posix()}; rows {len(res.rows)} "
          f"from {res.sources}")
    for s in SETS + ["pool4"]:
        st = stats[s]
        print(f"P2 - z11a {s}: {st['mean']:+.4f} z {st['z']:.1f} n {st['n']}")
    for m in missing:
        print("missing:", m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
