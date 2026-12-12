# 표 2. 일반화 세트와 숨겨진 테스트 (PESQ-WB)

| 세트 | 파일 수 | zw80 | z11a | P2 | P2 − z11a (대응) | z |
|---|---|---|---|---|---|---|
| validation | 164 | 3.6393 | 3.6893 | 3.8437 | +0.1544 | 14.1 |
| val_remix | 328 | 3.4907 | 3.5459 | 3.7154 | +0.1695 | 18.6 |
| G_unseen_test | 328 | 3.1729 | 3.3283 | 3.6026 | +0.2743 | 25.2 |
| G_unseen2_test | 328 | 2.8019 | 2.9625 | 3.2691 | +0.3066 | 29.9 |
| G_unseen3_test | 328 | 2.7442 | 2.8637 | 3.1436 | +0.2799 | 26.2 |
| G_multi_test | 164 | 2.7413 | 2.9182 | 3.2950 | +0.3767 | 25.8 |
| G_low | 328 | 2.3062 | 2.3348 | 2.5946 | +0.2598 | 20.9 |
| 합산: G_unseen/2/3 + G_multi test | 1148 | 2.8828 | 3.0324 | 3.3322 | +0.2998 | 52.2 |
| 숨겨진 테스트 (리더보드) | 483 | 3.0931 | 3.2910 | 3.6179 | +0.3269 | — |

- z11a·P2(·최종) 값: 커밋된 파일별 CSV (results/perfile/<config>/<split>.csv)의 평균 = experiments.csv의 깨끗한 행 (스크립트가 일치 확인). zw80: results/experiments.csv의 깨끗한 행.
- 대응 차이: 같은 파일끼리 PESQ 차의 평균, z = 평균 / (표준편차 / √n).
- 합산 행: P2 관문의 주 기준 세트 (G_unseen_test + G_unseen2_test + G_unseen3_test + G_multi_test, 1148개).
- G_unseen / G_unseen2 / G_unseen3: 학습에 없는 잡음 녹음 (각각 MUSAN·ESC-50·DEMAND / FSD50K·UrbanSound8K·WHAM! / CochlScene·TAU), SNR -5/0/5/10 dB. G_multi: 두 잡음 0 dB. G_low: validation 잡음을 -5/-10 dB로 다시 섞음.
- 숨겨진 테스트 점수는 docs/leaderboard.md의 Calibration 표에서만 읽음 (z 없음: 파일별 점수 비공개).
