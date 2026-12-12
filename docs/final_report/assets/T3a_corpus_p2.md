# 표 3a. P2: 세트·잡음 코퍼스별 PESQ-WB (z11a 대비)

| 세트 | 잡음 코퍼스 | 파일 수 | noisy | z11a | P2 | P2 − z11a | P2 < z11a 비율 |
|---|---|---|---|---|---|---|---|
| validation | NOISEX-92 | 52 | 1.282 | 3.502 | 3.689 | +0.187 | 4% |
| validation | Nonspeech | 112 | 1.447 | 3.776 | 3.916 | +0.139 | 7% |
| val_remix | NOISEX-92 | 104 | 1.351 | 3.392 | 3.585 | +0.193 | 7% |
| val_remix | Nonspeech | 224 | 1.367 | 3.617 | 3.776 | +0.158 | 4% |
| G_unseen_test | DEMAND | 110 | 1.799 | 3.651 | 3.801 | +0.150 | 7% |
| G_unseen_test | ESC-50 | 109 | 1.201 | 3.063 | 3.405 | +0.342 | 1% |
| G_unseen_test | MUSAN | 109 | 1.255 | 3.268 | 3.599 | +0.331 | 1% |
| G_unseen2_test | FSD50K | 109 | 1.222 | 3.065 | 3.383 | +0.318 | 3% |
| G_unseen2_test | UrbanSound8K | 109 | 1.195 | 3.023 | 3.326 | +0.303 | 3% |
| G_unseen2_test | WHAM! | 110 | 1.171 | 2.801 | 3.100 | +0.299 | 2% |
| G_unseen3_test | CochlScene | 164 | 1.197 | 2.757 | 3.078 | +0.321 | 5% |
| G_unseen3_test | TAU 2020 Mobile | 164 | 1.230 | 2.971 | 3.210 | +0.239 | 5% |
| G_multi_test | DEMAND + ESC-50 | 55 | 1.114 | 2.975 | 3.334 | +0.358 | 0% |
| G_multi_test | DEMAND + MUSAN | 55 | 1.181 | 3.179 | 3.508 | +0.329 | 0% |
| G_multi_test | ESC-50 + MUSAN | 54 | 1.073 | 2.595 | 3.038 | +0.444 | 2% |
| G_low | NOISEX-92 | 104 | 1.054 | 1.871 | 2.110 | +0.239 | 14% |
| G_low | Nonspeech | 224 | 1.119 | 2.550 | 2.820 | +0.269 | 6% |

- 출처: results/perfile/{gru_v8p2z11a,r2post_p2}/<split>.csv + 각 세트 samples.csv의 noise_collection.
- G_multi는 두 코퍼스를 같은 전력으로 합친 0 dB 혼합.
