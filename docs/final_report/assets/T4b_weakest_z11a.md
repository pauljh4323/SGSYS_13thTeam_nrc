# 표 4b. gru_v8p2z11a: PESQ가 가장 낮은 잡음 유형 (파일 8개 이상)

| 구분 | 세트 | 코퍼스 | 잡음 유형 | 파일 수 | noisy PESQ | z11a PESQ | 향상 (Δ) |
|---|---|---|---|---|---|---|---|
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc02 | 14 | 1.093 | 2.444 | 1.351 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc40 | 12 | 1.100 | 2.560 | 1.460 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc22 | 16 | 1.292 | 2.657 | 1.365 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | Restaurant | 32 | 1.194 | 2.675 | 1.482 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | Cafe | 41 | 1.202 | 2.692 | 1.489 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc25 | 19 | 1.174 | 2.703 | 1.528 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | CrowdedIndoor | 34 | 1.223 | 2.726 | 1.504 |
| unseen 잡음 (하위 10) | G_unseen3_test | TAU 2020 Mobile | shopping_mall | 49 | 1.209 | 2.739 | 1.530 |
| unseen 잡음 (하위 10) | G_unseen3_test | TAU 2020 Mobile | airport | 32 | 1.147 | 2.740 | 1.593 |
| unseen 잡음 (하위 10) | G_unseen2_test | UrbanSound8K | drilling | 14 | 1.110 | 2.760 | 1.650 |
| G_low (하위 5) | G_low | NOISEX-92 | factory | 10 | 1.031 | 1.637 | 0.606 |
| G_low (하위 5) | G_low | NOISEX-92 | aircraft_cockpit | 28 | 1.035 | 1.686 | 0.651 |
| G_low (하위 5) | G_low | NOISEX-92 | destroyer_operations | 10 | 1.052 | 1.711 | 0.659 |
| G_low (하위 5) | G_low | NOISEX-92 | destroyer_engine | 10 | 1.068 | 1.802 | 0.734 |
| G_low (하위 5) | G_low | NOISEX-92 | military_vehicle | 10 | 1.040 | 1.822 | 0.782 |

- unseen 잡음 = G_unseen / G_unseen2 / G_unseen3 test (학습에 없는 녹음, SNR -5/0/5/10 dB). WHAM!의 loc* 는 녹음 장소 (카페·식당·바 babble).
- G_low는 validation 잡음을 -5 / -10 dB로 다시 섞은 세트 (보이는 잡음 유형, 낮은 SNR).
- G_multi_test는 유형 조합이 많아 제외 (표 4a 참고).
