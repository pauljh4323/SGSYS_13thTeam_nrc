# 최종 보고서 자료 (표·그림)

생성: `conda run -n nrc python scripts/report/make_assets.py` (다시 실행하면 전부 새로 씀; z12 행이 생기면 자동 반영).
입력: `results/experiments.csv` (깨끗한 해시 행만; 읽은 곳: working tree, exp/r2-final, exp/r2-dpesq, exp/r2-ens, exp/r2-soup, exp/r2-mpost, exp/r2-diag, exp/r2-aug), 각 문서, `logs/train_log_*.csv`,
eval.py 파일별 CSV (`outputs/<config>/eval_<split>.csv`, git 미포함; 찾은 폴더: OPR_HR/outputs, OPR_HR_aug/outputs).
숨겨진 테스트 점수는 `docs/leaderboard.md`의 Calibration 표에서만 읽습니다.
그림: matplotlib, 300 dpi, 글꼴 Malgun Gothic, 색맹 안전 팔레트 (dataviz 기본 팔레트 1-4번 슬롯, 선 모양·마커로 이중 부호화).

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
| 스펙트로그램 (기존, z10a) | ../../figures/r2_final/{babble,broadband,tonal,impulsive,low_snr}.png, 설명 ../../figures/r2_final/README.md (exp/r2-final) | 6. 스펙트로그램과 청취 분석 |
| 0.66 kHz 선 성분 분석 (기존) | ../../figures/r2_line_bins.png (exp/r2-final) | 6. 청취 분석, 7. 한계 |
| 청취 자료 (git 미포함) | listening/r2/index.md (`scripts/report/make_listening.py`) | 6. 청취 분석 |

## 채우지 못한 값
- T1 조교 예시 모델: SNR별 PESQ 없음 (공지에 전체 평균만 있음)
- 숨겨진 테스트 점수 대기: gru_v8p2z11a (sub-20261203)
- 1차 dsp-v7 숨겨진 테스트 점수: docs/leaderboard.md에 기록 없음
