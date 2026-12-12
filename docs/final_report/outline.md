# 최종 보고서 개요 (2026-12-14 제출)

형식: A4 약 10쪽, 맑은 고딕 또는 나눔고딕 11 pt. 팀: 13조 잡음처리반.
각 절 아래의 문서·그림을 근거로 씁니다. 브랜치 이름이 없으면 `r2-prep`에 있는 파일입니다.
숫자는 `results/experiments.csv`와 각 문서의 값을 그대로 옮기고, 순위는 `docs/leaderboard.md`에서만 인용합니다.
표·그림은 `scripts/report/make_assets.py`가 `docs/final_report/assets/`에 만듭니다 (목록과 빈 칸: `assets/README.md`).
절 구성: 과제 공지의 5개 필수 절 (제목은 공지 문구 그대로). `assets/README.md`의 "절" 열은 아직 이전 9개 절 번호를 씁니다
(`make_assets.py`의 `sec` 값; 이 개요가 기준).

## 머리말 (0.25쪽, 절 번호 없음)
- 과제, 평가 지표 (PESQ-WB 순위, SNR 보조), 숨겨진 테스트 483개 파일 (16 kHz 모노 48000 샘플, train/validation에 없는 잡음 포함).
- 최종 제출: 1차 tag `dsp-v7` / `sub-20261116`; 2차 P2 = `r2-ready` 5ba0ca1, 제출 저장소 2ae29b4 = `sub-20261209`
  (`docs/submissions.md`; 최종 모델이 바뀌면 그 태그로 갱신).
- 근거: `README.md` 첫 부분, `CLAUDE.md` Rounds.

## 1. 챌린지 진행 과정 (초기 접근, 회차별 변경 사항과 이유, 기대에 못 미친 실험에서 확인한 점) (2쪽)
- 초기 접근 (1차, 전통 신호 처리): Wiener → MMSE-LSA → HRNR → 2대역 bias → SPP 가중 잡음 PSD (dsp-v1 … dsp-v7).
  근거: `docs/submissions.md`, `docs/exp_dsp_g.md`, `docs/exp_dsp_h.md`, `docs/exp_dsp_k.md`, `docs/exp_oracle.md`, `docs/exp_dsp_p.md` (`main`).
- 회차별 변경 사항과 이유 (2차, 딥러닝): `gru_v1` … `gru_v5b` (`dl-main`) → 미분 가능한 PESQ (`exp/r2-dpesq`: `docs/exp_r2_dpesq.md`)
  → `rms_norm` + 동적 혼합 + clean 쪽 증강 (`exp/r2-dmix`: `docs/exp_r2_dmix.md`) → z3e → zw80 → z11a (외부 잡음 학습)
  → P1 → P2 (사전학습 모델 융합 + PESQ 후처리, `docs/exp_r2_post.md`). 승격 규칙: `CLAUDE.md` Round-2 promotion.
- 그림 2 `assets/F2_score_history.png` (validation, G_unseen3_test, 숨겨진 테스트 점수 이력).
- 부록 S1 `assets/S1_lineage.md` (2차 채택 계보, 단계별 변경과 이유).
- 기대에 못 미친 실험에서 확인한 점: 부록 S2 `assets/S2_not_adopted.md` (P1 포함), 근거 `docs/ai_report/round1.md`
  "시도했으나 채택하지 않은 방법", `docs/exp_r2_v6.md`, `docs/exp_r2_v7.md`, `docs/exp_r2_mgan.md`, `docs/r2_diag.md`
  (`exp/r2-v6`, `exp/r2-v7`, `exp/r2-mgan`), `docs/exp_r2_ens.md` (`exp/r2-ens`), `docs/exp_r2_soup.md` (`exp/r2-soup`),
  `docs/exp_r2_mpost.md` (`exp/r2-mpost`), `gru_v8p2z4w` (`docs/exp_r2_dmix.md`), 잡음 분석 `docs/r2_noise_analysis.md` (`exp/r2-noise-analysis`).

## 2. 사용한 알고리즘 (입력 표현, 모델 구조, 손실 함수, 후처리 중 성능에 영향을 준 선택과 이유) (2쪽)
- 1차 요약: MMSE-LSA + HRNR 처리 순서 (README "알고리즘 요약", `src/nrc/methods/mmse_lsa.py`).
- 입력 표현: `rms_norm` 후 STFT 크기·위상 (z11a), 각 사전학습 모델의 자체 입력 표현; 융합·후처리는 STFT bin 단위.
- 모델 구조: z11a (Conv2d + BiGRU 극좌표 마스크, 자체 학습) + MP-SENet DNS + ZipEnhancer (사전학습)
  → 크기 기준 LS 이득 맞춤 → bin별 softmax 융합 → 후처리 이득 2σ(g) → iSTFT, z11a 출력 레벨로 복원.
  대체 경로: 6 s 초과·무음 입력은 z11a 단독, `main.py --z11a-only`.
  근거: `src/nrc/methods/p2_fusion.py`, `src/nrc/models/postfilt.py`, `docs/exp_r2_post.md`.
- 그림 1 `assets/F1_p2_flow.png` (P2 흐름, 파라미터 수, 파일당 CPU 시간); 부록 S3 `assets/S3_z11a_model.png` (z11a 가지, 텐서 크기).
- 손실 함수: z11a는 미분 가능한 PESQ 손실 (`docs/exp_r2_dpesq.md`), 융합·후처리 필터는 PESQ 기반 학습 (`docs/exp_r2_post.md`).
- 성능에 영향을 준 선택과 이유: `rms_norm` (레벨 불변성), 외부 잡음 학습 (일반화), bin별 융합과 후처리 (P2 − z11a 차이는 4절 표 2).

## 3. 데이터와 학습 설정 (학습·검증 데이터, 전처리·증강, 주요 학습 설정, 최종 모델·가중치 선택 기준, 외부 데이터·공개 코드·사전학습 가중치의 출처와 사용 범위) (1.5쪽)
- 학습·검증 데이터: 챌린지 train split으로 학습, validation은 체크포인트 선택, val_remix는 보조 검증 (선택에 사용하지 않음),
  일반화 세트 G_unseen/2/3_test, G_multi_test, G_low (`exp/r2-gen`의 `docs/r2_gen_suite.md`).
- 전처리·증강: `rms_norm`, 동적 혼합, clean 쪽 증강, 외부 잡음 혼합 (`docs/exp_r2_dmix.md`).
- 주요 학습 설정: 단계별 표 (seed, lr, epoch, 손실, 증강) — README 2차 4절, `configs/dl/*.yaml` (`dl-main`, `exp/r2-dpesq`, `exp/r2-dmix`);
  후처리 필터 학습 데이터·설정은 `docs/exp_r2_post.md`.
- 최종 모델·가중치 선택 기준: `CLAUDE.md` Round-2 promotion (4세트 대응 PESQ 차이 > 0, z ≥ 2, 보조 조건), 누적 하한;
  보정표 `docs/leaderboard.md` Calibration (validation vs 숨겨진 테스트).
- 외부 데이터·공개 코드·사전학습 가중치: MP-SENet DNS (MIT), ZipEnhancer 16k (Apache-2.0), torch-pesq (학습 손실만),
  외부 잡음 코퍼스 (DEMAND / ESC-50 / MUSAN 등) — 출처, 버전, 라이선스, 분할, train/validation 사용 여부는 `docs/external_data.md`,
  코드 출처는 `src/nrc/ext/*/SOURCE.md`, `docs/references.md`.

## 4. 실험 결과와 분석 (같은 Validation에서 최종·예제·이전 제출·주요 실험의 PESQ-WB/SNR 표, 대표 사례 스펙트로그램·청취, 줄어든 잡음·보존된 말소리·성능이 떨어진 조건) (3.5쪽)
- 같은 validation 비교표: 표 1 `assets/T1_validation.md` (noisy, 조교 예시, 1차 제출 dsp-v7, v5b, v8p2, 이전 제출 z3e / zw80 / z11a,
  P1, 최종 P2; PESQ-WB, 목표 SNR별 PESQ, 출력 SNR).
- 일반화와 숨겨진 테스트: 표 2 `assets/T2_generalization.md` (val_remix, G_unseen/2/3_test, G_multi_test, G_low, 숨겨진 테스트;
  P2 − z11a 대응 차이·z), 표 3a `assets/T3a_corpus_p2.md` (세트·코퍼스별).
- 그림 3 `assets/F3_pesq_vs_snr.png` (PESQ vs 출력 SNR), 그림 4 `assets/F4_pesq_by_snr.png` (입력 SNR별 PESQ, z11a vs P2).
- 대표 사례 스펙트로그램·청취: 그림 5 `assets/F5_spectrograms.png` (babble / 광대역 / 충격성 / 낮은 SNR 4개 파일,
  noisy / clean / z11a / P2, 같은 dB 눈금; 파일 `assets/F5_files.md`), 청취 자료 `listening/r2_final/index.md` (git 미포함, make_assets.py가 생성).
  1차 그림: `docs/figures/dsp_k_speaker007_utt01_seg00{01,05,06,12}.png`, `docs/figures/wiener_baseline_*.png`.
- 줄어든 잡음·보존된 말소리: 그림 5의 사례별 관찰 (잔여 잡음, 고역 자음·고조파 보존, 레벨 변화), 형식은 `docs/ai_report/round1.md`
  "스펙트로그램·청취 분석".
- 성능이 떨어진 조건: 표 3b `assets/T3b_weakest_p2.md` (약한 잡음 유형), 표 3c `assets/T3c_p2_below_z11a.md` (P2 < z11a 비율).
  지면이 부족하면 표 3d `assets/T3d_worst_p2.md` (최저 5개 파일), 표 3e `assets/T3e_largest_drop_p2.md` (z11a 대비 최대 하락 5개)는 부록으로.

## 5. 한계와 개선 방향 (남은 오류·취약 잡음 조건, 다음 개선 방법, 참고 문헌) (1쪽)
- 남은 오류·취약 잡음 조건: 저 SNR 군중·교통 잡음 (표 3d), bin별 융합의 위상 상쇄 위험 (표 3e), 외부 잡음에서 validation 대비 PESQ 하락
  (값은 표 2), 약 0.66 kHz 선 성분 (그림 5), SNR 하락 (PESQ 손실이 레벨·위상을 제약하지 않음), P2의 CPU 시간 (파일당 약 28 s, 그림 1),
  단일 seed, GPU 학습의 비트 단위 비재현성, 일반화 세트 overlap 검사의 하한 성격.
- 다음 개선 방법: 근거가 있는 항목만 (`docs/exp_r2_post.md`, `docs/round2_plan.md`의 미실행 항목).
- 참고 문헌: `docs/references.md` (팀 확인 완료 항목만), torch-pesq, MP-SENet, ZipEnhancer, 외부 데이터 코퍼스 (`docs/external_data.md`).
  AI 활용 보고서: `docs/ai_report/round1.md`, `docs/ai_report/round2.md`.

## 쪽수 배분
머리말 0.25 + 1절 2 + 2절 2 + 3절 1.5 + 4절 3.5 + 5절 1 = 10.25쪽 (부록 표 3d·3e, S1–S3는 쪽수 밖으로 옮길 수 있음).
