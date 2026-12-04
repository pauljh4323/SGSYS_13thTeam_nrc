# 표 4a. gru_v8p2z11a: 세트·코퍼스별 PESQ-WB

| 세트 | 잡음 코퍼스 | 파일 수 | noisy PESQ | z11a PESQ | 향상 (Δ) | 출력 SNR (dB) |
|---|---|---|---|---|---|---|
| validation | NOISEX-92 | 52 | 1.282 | 3.502 | 2.219 | 0.03 |
| validation | Nonspeech | 112 | 1.447 | 3.776 | 2.330 | -0.23 |
| G_unseen_test | DEMAND | 110 | 1.799 | 3.651 | 1.851 | -0.08 |
| G_unseen_test | ESC-50 | 109 | 1.201 | 3.063 | 1.862 | -0.04 |
| G_unseen_test | MUSAN | 109 | 1.255 | 3.268 | 2.013 | -0.24 |
| G_unseen2_test | FSD50K | 109 | 1.222 | 3.065 | 1.844 | 0.00 |
| G_unseen2_test | UrbanSound8K | 109 | 1.195 | 3.023 | 1.828 | 0.08 |
| G_unseen2_test | WHAM! | 110 | 1.171 | 2.801 | 1.630 | 0.02 |
| G_unseen3_test | CochlScene | 164 | 1.197 | 2.757 | 1.560 | 0.05 |
| G_unseen3_test | TAU 2020 Mobile | 164 | 1.230 | 2.971 | 1.741 | 0.07 |
| G_multi_test | DEMAND + ESC-50 | 55 | 1.114 | 2.975 | 1.862 | 0.10 |
| G_multi_test | DEMAND + MUSAN | 55 | 1.181 | 3.179 | 1.998 | -0.03 |
| G_multi_test | ESC-50 + MUSAN | 54 | 1.073 | 2.595 | 1.521 | 0.03 |
| G_low | NOISEX-92 | 104 | 1.054 | 1.871 | 0.817 | 0.04 |
| G_low | Nonspeech | 224 | 1.119 | 2.550 | 1.431 | 0.02 |

- 출처: eval.py 파일별 CSV (outputs/<config>/eval_<split>.csv, git 미포함) + 각 세트 samples.csv의 noise_collection.
- G_multi는 두 코퍼스를 같은 전력으로 합친 0 dB 혼합.
