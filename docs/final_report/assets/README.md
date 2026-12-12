# 최종 보고서 자료 (표·그림, P2 제출 기준)

생성: `conda run -n nrc python scripts/report/make_assets.py` (다시 실행하면 이 폴더를 전부 새로 씀).
최종 모델이 정해지면 `--final <eval 설정 이름>` (필요하면 `--final-hidden-key <Calibration 표의 모델 이름>`)으로 표 1·2, 그림 2·3·4에 추가됩니다.
이번 생성: 최종 모델 없음 (P2까지)

## 입력 (숫자는 아래에서만 읽음)
- `results/experiments.csv`: 깨끗한 해시 행만 (읽은 곳: working tree, exp/r2-final, exp/r2-dpesq, exp/r2-ens, exp/r2-soup, exp/r2-mpost, exp/r2-diag, exp/r2-aug, exp/r2-ext, exp/r2-ideas, exp/r2-z13, exp/r2-post, exp/r2-p3).
- 파일별 CSV (커밋됨): `results/perfile/gru_v8p2z11a/<split>.csv`, `results/perfile/r2post_p2/<split>.csv` (split = validation, val_remix, gen_unseen_test, gen_unseen2_test, gen_unseen3_test, gen_multi_test, gen_low). 하나라도 없으면 아무것도 쓰지 않고 없는 파일 목록을 출력한 뒤 종료 (exit 1).
- 숨겨진 테스트 점수: `docs/leaderboard.md`의 Calibration 표만 (dsp_k 2.0334 (sub-20261116), gru_v8p2zw80 3.0931 (sub-20261129), gru_v8p2z11a 3.2910 (sub-20261203), p2_fusion 3.6179 (sub-20261209)).
- P2 CPU 시간: `docs/exp_r2_post.md`의 e2e (d) 측정; 파라미터 수: `weights/*.pt` (torch.load weights_only=True).
- 그림 5 오디오: `data/` (잡음 입력·깨끗한 음성), `outputs/gru_v8p2z11a/<split>/`, `outputs/r2post_p2/<split>/` (캐시된 16-bit 출력, git 미포함); 제목의 PESQ는 커밋된 파일별 CSV 값.
- 그림: matplotlib, 300 dpi, 글꼴 Malgun Gothic, 색맹 안전 팔레트 (dataviz 기본 팔레트 1-4번 슬롯) + 마커·선 모양 이중 부호화.

## 자료 목록
| 자료 | 파일 | 보고서 절 (docs/final_report/outline.md) |
|---|---|---|
| 표 1 validation 비교 (noisy, 조교 예시, dsp-v7, v5b, v8p2, z3e, zw80, z11a, P1, P2) | T1_validation.md / .csv | 5. 결과 |
| 표 2 일반화 세트 + 숨겨진 테스트 (zw80 / z11a / P2, P2 − z11a 대응 차이·z) | T2_generalization.md / .csv | 5. 결과 |
| 표 3a P2 세트·코퍼스별 | T3a_corpus_p2.md / .csv | 5. 결과 |
| 표 3b P2 약한 잡음 유형 (8개 이상) | T3b_weakest_p2.md / .csv | 6. 스펙트로그램과 청취 분석, 7. 한계 |
| 표 3c P2 < z11a 파일 비율 (세트별) | T3c_p2_below_z11a.md / .csv | 6. 스펙트로그램과 청취 분석, 7. 한계 |
| 표 3d P2 최저 5개 파일, 표 3e z11a 대비 최대 하락 5개 | T3d_worst_p2.md, T3e_largest_drop_p2.md (+ .csv) | 6. 스펙트로그램과 청취 분석, 7. 한계 |
| 그림 1 P2 추론 흐름 (파라미터 수, 파일당 CPU 시간) | F1_p2_flow.png | 3. 알고리즘 |
| 그림 2 점수 이력 (validation, G_unseen3_test, 숨겨진 테스트) | F2_score_history.png | 2. 회차별 진행 과정 |
| 그림 3 PESQ vs 출력 SNR (P1·P2 강조) | F3_pesq_vs_snr.png | 5. 결과 |
| 그림 4 입력 SNR별 PESQ, z11a vs P2 (세트별) | F4_pesq_by_snr.png | 5. 결과 |
| 그림 5 스펙트로그램 4개 파일 (babble / 광대역 / 충격성 / 낮은 SNR) | F5_spectrograms.png, 파일 목록 F5_files.md | 6. 스펙트로그램과 청취 분석, 7. 한계 |
| 청취 자료 (git 미포함) | listening/r2_final/index.md + WAV 16개 | 6. 스펙트로그램과 청취 분석, 7. 한계 |
| 부록 S1 2차 채택 계보 | S1_lineage.md / .csv | 2. 회차별 진행 과정 |
| 부록 S2 채택하지 않은 실험 | S2_not_adopted.md / .csv | 2. 회차별 진행 과정 |
| 부록 S3 z11a 가지 구조 (층 크기·파라미터) | S3_z11a_model.png | 3. 알고리즘 |

## 채우지 못한 값 / 확인할 점
- T1 조교 예시 모델 (과제 공지): SNR별 PESQ 없음 (공지에 전체 평균만 있음)
- F2 dsp-v7: G_unseen3_test 행 없음
- F2 v5b: G_unseen3_test 행 없음
- F2 v8p2: G_unseen3_test 행 없음
- F2 z3e: G_unseen3_test 행 없음
- P1 (r2post_p1) G_unseen_test / G_unseen2_test: exp/r2-post의 -dirty 행만 있음 (이 브랜치 eval.py는 gen 세트 --from-perfile 미지원); 이 자료에는 쓰지 않음
- 보고서 절 이름: 과제 공지의 5개 절이 저장소에 없음 -> 자료 목록의 절 열은 현재 outline.md 기준
