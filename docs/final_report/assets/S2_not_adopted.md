# 부록 표 S2. 채택하지 않은 실험 (기준 모델 대비 PESQ 차이)

| 실험 | 기준 모델 | 측정 차이 (후보 - 기준) | 채택하지 않은 이유 | 근거 문서 |
|---|---|---|---|---|
| MetricGAN+ (gru_v6m1/m2/m3) | — | eval.py 행 없음 (사유 참고) | 학습된 판별기가 PESQ를 따라가지 못함 (상관 0.00/-0.08), 생성기가 판별기를 속임. 최고 val 2.6977/2.6688/2.6502 (v5b 2.6962 대비 +0.002/-0.027/-0.046, 학습 로그 기준, eval.py 행 없음) | exp/r2-dpesq:docs/exp_r2_mgan.md |
| CRM (v5b에서 이어서, gru_v6a) | gru_v5b_off | validation +0.0001; val_remix +0.0021 | epoch 2가 선택되어 사실상 v5b와 같음 (paired z 0.04 / 1.20) | exp/r2-dpesq:docs/exp_r2_v6.md |
| CRM 처음부터 학습 (gru_v7a) | gru_v5b_off | validation -0.0327; val_remix -0.0279 | 300 epoch 학습 후에도 v5b보다 낮은 수준에서 정체 | exp/r2-dpesq:docs/exp_r2_v7.md |
| 잡음 인식 입력 (gru_v6b) | gru_v5b_off | validation +0.0006; val_remix -0.0023 | dsp-v8 잡음 PSD + DD xi 입력을 더해도 차이 없음 (paired z 0.18 / -0.98) | exp/r2-dpesq:docs/exp_r2_v6.md |
| 균일 model soup (soup_b) | gru_v5b_off | validation -0.0014; val_remix -0.0011 | 미세조정 단계 가중치 평균이 v5b 이득을 희석 (paired z -3.22 / -3.60) | exp/r2-soup:docs/exp_r2_soup.md |
| 마스크 앙상블 (E1g 기하평균) | gru_v8p2x_rmsn | validation -0.0107; val_remix -0.0153 | 평균이 PESQ 미세조정된 마스크를 약하게 만듦; 산술평균 E1/E2는 더 나쁨 (z -2.73 / -4.10) | exp/r2-ens:docs/exp_r2_ens.md |
| 마스크 후처리 (SNR 적응 γ) | gru_v5b_off | validation -0.0038; val_remix -0.0045 | train에서 튜닝한 마스크 날카롭게 하기가 held-out에서는 음성도 제거 (train-val 격차 0.45) | exp/r2-mpost:docs/exp_r2_mpost.md |
| 미분 PESQ 변형 (gru_v8p3) | gru_v8p2x_rmsn | validation -0.0704; val_remix -0.0872 | 같은 단계의 v8p2x + rms_norm이 더 높음 | exp/r2-dpesq:docs/exp_r2_dpesq.md |
| BiGRU H 384 확장 (z4w) | gru_v8p2z3e | validation -0.0079; val_remix +0.0027; G_unseen_test -0.0150 | 폭을 늘려도 일반화 이득 없음 (G_unseen paired -0.015, z -3.0) | exp/r2-final:docs/r2_gen_suite.md |
| 외부 데이터 직접 학습 (z6a) | gru_v8p2z3e | validation -0.0355; val_remix -0.0270; G_unseen_test +0.3526 | unseen 잡음 +0.35, 그러나 validation -0.035 / val_remix -0.027로 규칙 미달 → WiSE-FT (zw80)로 대체 | exp/r2-final:docs/exp_r2_ext.md |
| 대조 실험 (z7, H 256) | gru_v8p2zw80 | validation -0.0217; G_unseen_test +0.0000; G_multi_test +0.0109 | 일반화 세트 pooled Δ -0.001 (z -0.2): 주 기준 미달 | exp/r2-final:docs/exp_r2_ext.md |
| 챌린지 잡음 확대·저 SNR (z8c) | gru_v8p2z7w | validation -0.0024; G_unseen_test -0.0156; G_multi_test -0.0071 | pooled Δ -0.011 (z -3.0): 주 기준 미달 | exp/r2-final:docs/exp_r2_ext.md |
| 극좌표 위상 마스크만 (z9a) | gru_v8p2z8w | validation +0.0201; G_unseen_test +0.0173; G_multi_test +0.0055 | 규칙은 통과했으나 z9b (위상 + 이득)가 모든 세트에서 더 높음 | exp/r2-final:docs/exp_r2_ext.md |
| 외부 잡음 미세조정 변형 (z10b) | gru_v8p2z9b | validation -0.0046; G_unseen_test +0.0405; G_unseen2_test +0.0441; G_multi_test +0.0354 | 규칙은 통과했으나 z10a의 pooled 평균이 더 높음 (3.0823 vs 3.0774) | exp/r2-final:docs/exp_r2_ext.md |
| 시간 이동 TTA (K=2) | gru_v8p2z10a | validation +0.0042; G_unseen_test +0.0076; G_unseen2_test +0.0057; G_multi_test -0.0091 | pooled Δ +0.0035, z 1.81 < 2.5 (외부 아이디어 기준); CPU 시간 약 2배 | exp/r2-final:docs/exp_r2_ext.md |
| 0.66 kHz 선 성분 캡 (lc_low02) | gru_v8p2z10a | validation -0.1953; G_unseen_dev -0.3156; G_unseen2_dev -0.3708; G_multi_dev -0.5191 | 누설 bin이 음성 bin이기도 해서 PESQ 대폭 하락 (dev z -16 ~ -20) | exp/r2-final:docs/exp_r2_ext.md |
| 합성 babble (z11b) | — | eval.py 행 없음 (사유 참고) | dev 선택 지표 3.1060 < z10a 3.1233 (epoch 6 이후 하락), test 평가 없이 종료 | exp/r2-final:docs/exp_r2_ext.md |
| 잡음 유형별 dsp/gru 혼합 (분석) | — | eval.py 행 없음 (사유 참고) | 유형별 혼합 가중치의 상한 이득 약 +0.02, 라우팅은 모든 유형에서 gru 선택 → 이득 0 | exp/r2-diag:docs/r2_diag.md |
| 사전학습 모델 zero-shot (DFN3) | gru_v8p2z3e | validation -1.5515; G_unseen_test -0.7524; G_multi_test -0.5963 | 공개 모델 중 최고지만 unseen 잡음에서 z3e보다 -0.75 | exp/r2-final:docs/r2_gen_suite.md |
| P1: z11a 출력에만 후처리 필터 | gru_v8p2z11a | validation +0.0075; val_remix +0.0150; G_unseen3_test +0.0358; G_low +0.0211 | 관문은 통과 (G_unseen3_test +0.036, z 6.0)했으나 P2가 모든 세트에서 더 높음 | docs/exp_r2_post.md |

- 차이는 results/experiments.csv의 두 eval.py 평균의 차 (비대응); 이유에 적힌 z는 문서의 paired 분석 값.
- 기준 모델 = 당시의 제출 후보 (실험 시점 기준).
