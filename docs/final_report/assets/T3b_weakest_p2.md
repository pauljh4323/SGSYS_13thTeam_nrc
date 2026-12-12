# 표 3b. P2: PESQ가 가장 낮은 잡음 유형 (파일 8개 이상)

| 구분 | 세트 | 코퍼스 | 잡음 유형 | 파일 수 | noisy | z11a | P2 | P2 − z11a |
|---|---|---|---|---|---|---|---|---|
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc02 | 14 | 1.093 | 2.444 | 2.732 | +0.288 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc40 | 12 | 1.100 | 2.560 | 2.856 | +0.296 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc25 | 19 | 1.174 | 2.703 | 3.009 | +0.306 |
| unseen 잡음 (하위 10) | G_unseen3_test | TAU 2020 Mobile | airport | 32 | 1.147 | 2.740 | 3.009 | +0.269 |
| unseen 잡음 (하위 10) | G_unseen3_test | TAU 2020 Mobile | shopping_mall | 49 | 1.209 | 2.739 | 3.016 | +0.277 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | Restaurant | 32 | 1.194 | 2.675 | 3.020 | +0.345 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | Cafe | 41 | 1.202 | 2.692 | 3.022 | +0.331 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc22 | 16 | 1.292 | 2.657 | 3.042 | +0.385 |
| unseen 잡음 (하위 10) | G_unseen3_test | CochlScene | CrowdedIndoor | 34 | 1.223 | 2.726 | 3.050 | +0.324 |
| unseen 잡음 (하위 10) | G_unseen2_test | WHAM! | loc07 | 20 | 1.103 | 2.778 | 3.063 | +0.286 |
| G_low (하위 5) | G_low | NOISEX-92 | aircraft_cockpit | 28 | 1.035 | 1.686 | 1.933 | +0.247 |
| G_low (하위 5) | G_low | NOISEX-92 | destroyer_operations | 10 | 1.052 | 1.711 | 1.952 | +0.241 |
| G_low (하위 5) | G_low | NOISEX-92 | factory | 10 | 1.031 | 1.637 | 1.978 | +0.342 |
| G_low (하위 5) | G_low | NOISEX-92 | hf_channel | 8 | 1.091 | 1.864 | 2.013 | +0.149 |
| G_low (하위 5) | G_low | NOISEX-92 | broadband_noise | 20 | 1.026 | 1.900 | 2.053 | +0.153 |
| validation·val_remix (하위 3) | val_remix | NOISEX-92 | factory | 10 | 1.301 | 3.114 | 3.276 | +0.162 |
| validation·val_remix (하위 3) | val_remix | NOISEX-92 | aircraft_cockpit | 28 | 1.140 | 3.084 | 3.303 | +0.219 |
| validation·val_remix (하위 3) | val_remix | Nonspeech | traffic_vehicle | 18 | 1.472 | 3.293 | 3.498 | +0.205 |

- unseen 잡음 = G_unseen / G_unseen2 / G_unseen3 test. WHAM!의 loc* 는 녹음 장소 (카페·식당·바 babble).
- G_multi_test는 유형 조합이 많아 제외 (표 3a 참고).
