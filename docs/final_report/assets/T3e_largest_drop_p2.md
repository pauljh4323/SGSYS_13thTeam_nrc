# 표 3e. z11a 대비 P2 하락이 가장 큰 5개 파일 (7개 세트 전체)

| 세트 | segment_id | 코퍼스 | 잡음 유형 | 입력 SNR (dB) | noisy | z11a | P2 | P2 − z11a |
|---|---|---|---|---|---|---|---|---|
| val_remix | speaker016_utt01_seg0006_vr1 | NOISEX-92 | military_vehicle | 10 | 1.432 | 3.692 | 2.369 | -1.322 |
| G_unseen2_test | speaker016_utt01_seg0006_gu21 | FSD50K | Trickle_and_dribble | 5 | 1.080 | 2.847 | 2.119 | -0.728 |
| val_remix | speaker007_utt02_seg0002_vr1 | Nonspeech | wind | 5 | 1.079 | 2.147 | 1.458 | -0.689 |
| G_low | speaker040_utt01_seg0008_gl1 | NOISEX-92 | destroyer_operations | -10 | 1.039 | 1.861 | 1.231 | -0.629 |
| G_unseen2_test | speaker040_utt01_seg0013_gu20 | UrbanSound8K | children_playing | 0 | 1.096 | 2.659 | 2.279 | -0.380 |

- P2의 bin별 융합은 후보마다 자기 위상을 유지하므로 같은 bin에서 위상이 상쇄될 수 있음 (docs/exp_r2_post.md 설계 위험).
