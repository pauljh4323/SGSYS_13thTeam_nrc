# 2026-2 신호및시스템 음성 잡음 제거 챌린지 — 13조 (잡음처리반)

단일 채널 음성의 잡음을 전통적 신호 처리만으로 제거하는 알고리즘입니다. 평가 지표는 광대역 PESQ(PESQ-WB, 16 kHz)이며 SNR은 보조 지표입니다.

## 제출 정보

- 챌린지 회차: **1차 챌린지 ("내 목소리를 구해줘!") — 전통적 신호 처리만 허용**
- 제출 알고리즘: 전통적 신호 처리만 사용 (기계학습·딥러닝, 학습된 모델이나 가중치 없음). 파라미터는 train 데이터에서 그리드 탐색으로 정했습니다.
- 제출 버전의 validation 결과: [docs/validation_results.md](docs/validation_results.md)

| 회차 | 제출일 | 태그 | 커밋 | 방법 | Validation PESQ | Validation SNR (dB) |
|---|---|---|---|---|---|---|
| 1 (첫 제출) | [date] | dsp-v7 | cdd4f07 | MMSE-LSA + HRNR + SPP 가중 잡음 PSD | 1.9884 | 12.84 |
| - (대체됨, 미제출) | - | dsp-v6 | d9d1be6 | MMSE-LSA + HRNR + 2대역 잡음 bias (1 kHz 기준 1.25 / 1.5) (`configs/dsp_h.yaml`) | 1.9637 | 12.70 |
| - (대체됨, 미제출) | - | dsp-v5 | fb1d2dc | MMSE-LSA + HRNR, hrnr_rho 0.3 (`configs/dsp_g.yaml`) | 1.9570 | 12.69 |
| - (대체됨, 미제출) | - | dsp-v4 | db1085e | MMSE-LSA + HRNR, 그리드 경계 alpha / xi_min / gmin (`configs/dsp_edge.yaml`) | 1.9497 | 12.72 |
| - (대체됨, 미제출) | - | dsp-v3 | 7080f9b | MMSE-LSA + HRNR + 100 Hz 고역 통과, alpha / xi_min 재조정 (`configs/dsp_retune.yaml`) | 1.9352 | 12.71 |
| - (대체됨, 미제출) | - | dsp-v2 | e68a073 | MMSE-LSA + HRNR + 100 Hz 고역 통과 (`configs/dsp_tune_c.yaml`) | 1.8746 | 12.64 |
| - (대체됨, 미제출) | - | dsp-v1 | af75105 | MMSE-LSA (`configs/mmse_lsa_top1.yaml`) | 1.7505 | 13.56 |

Validation = 공식 validation 세트 (164개 파일). `main.py`가 저장한 16-bit WAV를 `pesq==0.0.4` (광대역, 16 kHz)로 채점한 값입니다.
커밋 열은 제출 알고리즘의 코드 커밋이며, 태그 `dsp-v7`은 `main.py`, `src/`, `configs/`가 동일한 `main` 브랜치 커밋을 가리킵니다.
회차별 기록: [docs/submissions.md](docs/submissions.md).

## 알고리즘 요약

최소 평균 제곱 오차 로그 스펙트럼 진폭 추정기(MMSE-LSA; Ephraim & Malah, 1985)에 2단계 a priori SNR 추정과
고조파 재생(HRNR; Plapous, Marro & Scalart, 2006)을 결합했습니다. 구현: `src/nrc/methods/mmse_lsa.py`,
설정: `configs/submission.yaml` (= `configs/dsp_k.yaml`).

처리 순서: STFT → 잡음 추정 → a priori SNR (DD → TSNR → HRNR) → MMSE-LSA 이득 → ISTFT → 100 Hz 고역 통과 필터

1. **단시간 푸리에 변환(STFT)**: 1024점 Hann 창, hop 256 (16 kHz에서 64 ms / 16 ms)
   (`n_fft: 1024`, `hop: 256`, `window: hann`).
2. **잡음 추정**: 파일에서 에너지가 가장 낮은 10 % 프레임의 평균 파워로 시작하고 (`noise_fraction: 0.10`) 주파수 방향으로
   3개 빈을 평활합니다. 이를 음성 존재 확률(SPP) 가중 파일 전체 평균으로 다시 추정합니다 (`noise_est: spp_mean`;
   Gerkmann & Hendriks, 2012 참고):
   사전 확률 0.5, 고정 a priori SNR xi_H1 = 10 dB (`spp_xi_h1_db: 10`)로 사후 SPP
   P1 = 1 / (1 + (1 + xi_H1) exp(-gamma xi_H1 / (1 + xi_H1)))를 구하고,
   lambda(k) = sum_l (1 - P1) |Y|^2 / sum_l (1 - P1)로 주파수 빈별 잡음 PSD를 갱신하는 과정을 3회 반복합니다 (`spp_iters: 3`; 파일 전체 반복 방식은 자체 변형).
   마지막으로 주파수 의존 잡음 과대추정 계수(bias)를 곱합니다: 1 kHz 아래 1.25, 위 1.5, 200 Hz 폭 raised-cosine으로 연결
   (`noise_bias_low: 1.25`, `noise_bias_high: 1.5`; Kamath & Loizou, 2002의 2대역 과대추정 아이디어).
3. **a priori SNR — 결정 지향(DD)**: 사후 SNR gamma = |Y|^2 / 잡음 PSD. 1단계 a priori SNR은 결정 지향 평활
   (Ephraim & Malah, 1984; `alpha: 0.94`)로 구하고 `xi_min_db: -25`로 하한을 둡니다.
4. **a priori SNR — TSNR → HRNR** (`xi_mode: hrnr`): 2단계(TSNR) xi = |G_dd Y|^2 / 잡음. TSNR 추정 신호를 시간 영역으로
   재합성해 반파 정류로 고조파를 재생하고 다시 분석한 뒤, 최종 a priori SNR
   xi = (rho |G_tsnr Y|^2 + (1 - rho) |S_harmo|^2) / 잡음 을 사용합니다 (`hrnr_rho: 0.3`).
   켑스트럼 평활은 사용하지 않습니다 (`xi_cepstral_smoothing: false`).
5. **MMSE-LSA 이득**: G = xi / (1 + xi) * exp(0.5 * E1(v)), v = xi * gamma / (1 + xi), [`gmin_db: -30` dB, 0 dB]로 제한.
   향상된 진폭 = G * |Y|, 위상은 잡음 섞인 입력의 위상을 그대로 사용합니다.
6. **역 STFT(ISTFT)**: 원래 길이로 복원합니다.
7. **100 Hz 고역 통과 필터**: 4차 Butterworth 100 Hz, 순방향-역방향 적용 (영위상, `highpass_hz: 100`).

`configs/dsp_k.yaml`에는 `noise_bias: 1.25`도 있으나 `noise_bias_low` / `noise_bias_high`가 지정되어 있으므로 위의 2대역 계수가 적용됩니다.

파라미터는 400개 파일의 층화 train 부분집합에서만 단계별 그리드 탐색으로 정했습니다
(`configs/sweeps/dsp_tune_{a,b,c}.yaml`, 재조정 `configs/sweeps/dsp_retune_d{1,2,3}.yaml`, 그리드 경계 확장
`configs/sweeps/dsp_edge_e{1,2}.yaml`, paired 단계 `configs/sweeps/dsp_g_g{1..6}.yaml`, `configs/sweeps/dsp_h_h{1,2,3}.yaml`,
`configs/sweeps/dsp_k_k{1,2,3}.yaml`, `scripts/sweep.py`). 시도했으나 채택하지 않은 것: beta 차수 MMSE 이득
(You, Koh & Rahardja, 2005), 휴지 구간 확장기(pause expander), 상향 전용 국소 최소값 기반 시변 잡음 보정(`tv_noise`).

dsp-v1 대비 PESQ 향상의 대가로 validation SNR이 전체적으로 약 0.85 dB 낮아졌습니다. 입력 SNR 0/5 dB에서는 SNR이 개선되고
10/15 dB에서는 낮아집니다 (고역 통과 필터와 잡음 과대추정이 음성 에너지 일부를 제거하기 때문).

## 설치 방법

Python 3.12, pip만으로 설치할 수 있습니다 (conda 불필요):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows 명령 프롬프트(cmd)
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/Scripts/activate    # Windows Git Bash (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt`에는 `main.py` 실행에 필요한 고정 버전 의존성만 있습니다 (numpy, scipy, soundfile, pyyaml).
`r2-prep` 브랜치에서는 2차 챌린지용 `torch==2.15.0` (CPU)이 추가되어 있습니다 (아래 "2차 챌린지" 참고).

conda를 쓰는 경우 (전체 개발 환경, 평가 도구 포함):

```bash
conda env create -f environment.yml
conda activate nrc
```

평가·개발 도구 (PESQ, STOI, pandas, matplotlib, ...)는 `requirements-dev.txt`에 있습니다.

## 실행 방법

1. 잡음이 섞인 WAV 파일을 `input/` 폴더에 넣습니다 (하위 폴더 포함, 폴더 구조는 그대로 유지).
2. 저장소 폴더에서 다음을 실행합니다.

```bash
python main.py
```

3. 처리 결과가 `output/` 폴더에 **같은 파일명**으로 저장됩니다. 출력은 입력과 **샘플링 주파수, 채널 수, 샘플 수, WAV 서브타입(16-bit PCM, 24-bit PCM, float 등)이 같습니다** (`docs/robustness_check.md`).

- 다채널 입력은 모노로 평균해 처리한 뒤 결과를 모든 채널에 씁니다.
- 16 kHz가 아닌 입력은 16 kHz로 리샘플링해 처리한 뒤 원래 샘플링 주파수로 되돌립니다.
- 처리할 수 없는 파일은 원본을 그대로 복사합니다.
- CPU만 사용하며 오프라인으로 동작합니다. validation 164개 파일 처리에 CPU 13.7 s 걸렸습니다 (2026-11-11 측정, [docs/submissions.md](docs/submissions.md)).
- 경로를 직접 지정할 수 있습니다: `python main.py --input <noisy dir> --output <out dir>`. 설정 파일은 저장소 폴더 기준으로
  찾으므로 어느 작업 폴더에서 실행해도 되며 절대 경로를 쓰지 않습니다.

## Validation 결과

공식 validation 세트 (164개 파일, 화자 5명), `main.py` 출력 (16-bit WAV), PESQ-WB `pesq==0.0.4` 16 kHz, SNR = 과목 정의.
전체 표와 생성 방법: [docs/validation_results.md](docs/validation_results.md).

**전체**

| 세트 | n | PESQ noisy | PESQ dsp-v7 | ΔPESQ | SNR noisy (dB) | SNR dsp-v7 (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|
| validation | 164 | 1.3947 | 1.9884 | +0.5937 | 9.63 | 12.84 | +3.20 |

**목표 SNR별**

| 목표 SNR | n | PESQ noisy | PESQ dsp-v7 | ΔPESQ | SNR noisy (dB) | SNR dsp-v7 (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|
| 0 dB | 15 | 1.0796 | 1.3311 | +0.2515 | 0.00 | 6.86 | +6.86 |
| 5 dB | 38 | 1.2181 | 1.7486 | +0.5305 | 5.00 | 11.45 | +6.45 |
| 10 dB | 55 | 1.3575 | 1.9591 | +0.6016 | 10.00 | 12.90 | +2.90 |
| 15 dB | 56 | 1.6354 | 2.3559 | +0.7206 | 15.00 | 15.32 | +0.32 |

**잡음 난이도별**

| 난이도 | n | PESQ noisy | PESQ dsp-v7 | ΔPESQ | SNR noisy (dB) | SNR dsp-v7 (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|
| easy | 99 | 1.3112 | 2.0367 | +0.7255 | 8.23 | 12.63 | +4.40 |
| moderate | 41 | 1.5161 | 2.0202 | +0.5041 | 10.85 | 13.46 | +2.61 |
| hard | 24 | 1.5317 | 1.7348 | +0.2031 | 13.33 | 12.61 | -0.72 |

**val_remix (보조 검증)** — validation clean 음성을 다른 validation 잡음과 다시 섞은 328개 파일 (seed 1234).
파라미터 선택에는 사용하지 않는 보조 held-out 검증입니다.

| 세트 | n | PESQ noisy | PESQ dsp-v7 | ΔPESQ | SNR noisy (dB) | SNR dsp-v7 (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|
| val_remix | 328 | 1.3620 | 1.8942 | +0.5322 | 7.50 | 11.20 | +3.70 |

비교 (validation PESQ / SNR): 처리 전 입력 1.3947 / 9.63 dB, 과목 Wiener 베이스라인 1.5987 / 13.12 dB.

## 2차 챌린지

2차 챌린지(딥러닝, 2026-11-18 – 2026-12-13 KST) 제출본은 `r2-prep` 브랜치(태그 `r2-ready`)에 있습니다. 위의 1차 챌린지 내용(`dsp-v7`)은 `main` 브랜치 기준입니다.
조교 공지 체크리스트(실행 환경, 패키지, 모델·가중치 경로, 학습 설정, 추론 명령, seed, epoch, 주요 설정, 선택 가중치의 validation 점수, 절대 경로 수정 위치)를 아래 항목 순서대로 정리했습니다.

### 2차 챌린지 제출 정보

| 항목 | 내용 |
|---|---|
| 팀 | 13조 잡음처리반 |
| 회차 | 2차 챌린지 (딥러닝 허용) |
| 태그 / 커밋 | `[태그]` / `[커밋]` (제출 시 기입; 현재 후보 = 태그 `r2-ready`) |
| 제출 모델 | **K4-ch96** (`p2_fusion`, `configs/submission.yaml` = `configs/post/k4_ch96.yaml`, `exp/r2-k4loco`): `gru_v8p2z11a` + `rms_norm`, 공개 사전학습 모델 MP-SENet (DNS)·ZipEnhancer·**TF-Locoformer (DNS, MERL, Apache-2.0)**의 네 출력을 주파수 bin마다 학습된 softmax 가중치로 섞고 이득을 곱하는 후처리 CNN (K = 4, 채널 96, 팀원 아이디어 I13·I15) 1개, 출력은 저장 전 최대값 0.9로 맞춤 (I01). 가중치 `weights/gru_v8p2z11a.pt`, `weights/mpsenet_dns.pt`, `weights/zipenhancer.pt`, `weights/tfloco_dns_1.pt`, `weights/tfloco_dns_2.pt`, `weights/post_k4_ch96.pt` (아래 'K4-ch96' 항목). 직전 후보 P2-ens는 `configs/post/p2_ens.yaml`, 태그 `r2-p2ens` |
| 예비 (fallback) | `python main.py --z11a-only` = `gru_v8p2z11a` + `rms_norm` 단독 (`configs/submission_z11a.yaml`, 직전 제출 sub-20261203과 같은 설정; validation 3.6893 / −0.15 dB) |
| Python / 설치 / 추론 | Python 3.12, `pip install -r requirements.txt`, `python main.py` (1·2·5절) |
| 학습 계보 | `gru_v5b` → `gru_v8p2` → `gru_v8p2x` → `gru_v8p2y` → `gru_v8p2z2` → `gru_v8p2z3b` → `gru_v8p2z3d` → `gru_v8p2z3e` → `gru_v8p2z6a` (외부 데이터로 이어 학습); `gru_v8p2zw80` = 0.2 × `gru_v8p2z3e` + 0.8 × `gru_v8p2z6a`; `gru_v8p2z7w` = `gru_v8p2zw80`을 hidden 384로 넓혀 이어 학습; `gru_v8p2z8w` = `gru_v8p2z7w`를 hidden 512로 넓혀 이어 학습; `gru_v8p2z9b` = `gru_v8p2z8w`에 위상·크기 보정 출력층을 더해 이어 학습; `gru_v8p2z10a` = `gru_v8p2z9b`를 외부 잡음 코퍼스 6개로 이어 학습; 제출 `gru_v8p2z11a` = `gru_v8p2z10a`에 합성 잡음·잡음 스펙트럼 모양 무작위화를 더해 이어 학습 (4절) |
| Validation PESQ / SNR | **3.9859** / −3.56 dB (164개 파일, 게이트 출력 `scripts/eval.py`; SNR은 출력 레벨 0.9 정규화 때문에 낮음; 최종 값은 아래 'K4-ch96' 항목의 e2e 결과) |
| 추론 시간 | 3 s 파일 483개 CPU 4스레드 약 3.1시간 (파일당 23.3 s × 483, 2026-12-13, Intel Core i5-1240P; MP-SENet 4.5 s, ZipEnhancer 4.2 s, TF-Locoformer 13.5 s, `gru_v8p2z11a` 0.19 s, 후처리 0.94 s). PC가 느릴 때 약 4.5시간. 시간이 부족하면 `python main.py --z11a-only` |

#### K4-ch96 (2026-12-13 제출, `exp/r2-k4loco`, `docs/experiments/r2_k4loco.md`)

- 구성: P2와 같은 세 입력에 TF-Locoformer DNS 출력을 네 번째 후보로 더하고 (순서 z11a, MP-SENet, ZipEnhancer, TF-Locoformer; TF-Locoformer는 입력 정규화 없이 STFT 256/128, 출력 스펙트럼을 그대로 iSTFT), K = 4 후처리 CNN (채널 96)으로 섞은 뒤 출력 최대값을 0.9로 맞춥니다.
- 출처: 아이디어·후처리 가중치는 팀원 CHOI JUNYEONG의 브랜치 `CJY-ideas` (a55d483, `docs/ideas/I13_k4_locoformer.md`, `I15_k4_postfilter_wide.md`, `I01_p2_level_fix.md`)에서 추론 코드 방식과 가중치만 가져왔고 (병합하지 않음), TF-Locoformer 코드·가중치는 MERL 공식 저장소 https://github.com/merlresearch/tf-locoformer (commit 7a61546, Apache-2.0; Saijo et al., IWAENC 2024)에서 받았습니다.
- 후처리 학습 (팀원): P2 가중치에서 시작, 3 s 혼합 12,000개 (clean: 챌린지 train 80 % + LibriSpeech 20 %; 잡음: 챌린지 train 50 % + FSD50K train, ESC-50, MUSAN, NOISEX-92 14종, DEMAND train 9곳 50 %), PESQ 손실, Adam 1e-4 → 1e-5, batch 8, K = 4 채널 48 2,500 step 후 채널 96 6,000 step, seed 2. **NOISEX-92 라이선스 미확인.** step은 팀원 평가 세트(v5hu)에서 골랐습니다.
- 이식 확인: `main.py`로 validation 앞 20개 파일을 처리해 팀원의 파일별 PESQ와 최대 0.0008 차이 (기준 0.01). 우리 TF-Locoformer 코드는 원본 패키지(rotary-embedding-torch, einops) 출력과 비트 단위로 같습니다.
- 게이트 (P2-ens 대비, 결과 전에 커밋한 규칙 a7b29bf): G_unseen3_test +0.168 PESQ (z 16.3), validation +0.128 (z 11.5), 클리핑 0. 대조군 P2-ens + 출력 0.9 정규화는 +0.046 / +0.044 (이득의 약 1/4이 출력 레벨 정규화).
- **규칙 예외 (팀 결정, 2026-12-13 20시대 KST)**: 입력 레벨 평탄성 기준(평균 PESQ 범위 ≤ 0.02)을 validation 앞 40개 파일에서 확인한 값이 **0.0237**로 기준을 넘었습니다 (−30 dB 4.116, −20 dB 4.134, −10 dB 4.140, 0 dB 4.140; 같은 파일의 P2-ens는 모든 레벨 4.000).
  넘은 원인은 −30 dB 입력 하나이고 모든 레벨에서 P2-ens보다 높아, 팀이 이 기준의 예외로 정해 제출했습니다. 규칙 자체는 바꾸지 않았습니다.
- 출력 레벨: 저장 전 최대값 0.9 정규화로 PESQ는 오르지만 (레벨 불변 지표, 16-bit 양자화 손실 감소) SNR은 validation 약 −3.5 dB로 낮아집니다 (P2-ens −0.02 dB).
- 가중치 크기: `tfloco_dns_1.pt` 29,976,241 B, `tfloco_dns_2.pt` 29,974,125 B (원본 59,972,116 B를 비트 단위로 나눔), `post_k4_ch96.pt` 2,711,533 B; 제출 가중치 6개 모두 50 MB 미만.

**제출 가중치 선택 이유** — 숨겨진 테스트에는 train/validation에 없는 잡음 종류가 포함되므로, 처음 보는 잡음에 대한 일반화를 가장 크게 올리면서
챌린지 분포(validation, val_remix)의 손실은 정해 둔 범위 안에 두는 가중치를 골랐습니다.
1. `gru_v8p2z6a`(`gru_v8p2z3e`를 외부 음성·잡음으로 이어 학습)는 처음 보는 잡음에서 크게 올랐지만 (G_unseen_test +0.353, G_multi_test +0.515),
   validation −0.035, val_remix −0.027로 2차 승격 규칙의 보조 조건(−0.03, −0.02)을 넘지 못했습니다.
2. 그래서 두 가중치를 θ = (1 − α) · `gru_v8p2z3e` + α · `gru_v8p2z6a`로 섞었습니다 (WiSE-FT, Wortsman et al. 2022; 추가 학습 없음, `scripts/wise_ft.py`).
   α는 테스트 세트를 보기 전에 정한 규칙으로 골랐습니다: validation 대응 차이 ≥ −0.02인 α (0.2–0.8, 7개) 중 gen_unseen_dev와 gen_multi_dev 평균 PESQ가 가장 높은 α = 0.8.
3. 선택한 α = 0.8의 직전 후보 `gru_v8p2z3e` 대비 대응 차이: 일반화 테스트 3개 세트 합산(820개) +0.233 (z 16.9; `gru_v8p2z6a`와 같은 이득),
   validation −0.014, val_remix −0.005, G_low −0.005 (모두 1–3 SE 이내), 입력 레벨 −30/−20/−10/0 dB에서 같은 PESQ. 2차 승격 규칙(CLAUDE.md)의 네 조건을 모두 만족해 제출 가중치(sub-20261129)가 되었습니다.
4. 외부 데이터로 학습 데이터가 크게 늘었으므로 모델 크기가 병목인지 확인했습니다. `gru_v8p2zw80`을 같은 방법으로 이어 학습한 두 가중치를 비교했습니다:
   크기 그대로(hidden 256)인 `gru_v8p2z7`과, BiGRU를 hidden 384로 넓힌 뒤(새 유닛에서 나가는 가중치를 0으로 두어 넓힌 직후 출력이 `gru_v8p2zw80`과 같음, max |diff| 2.8e-7) 학습한 `gru_v8p2z7w`입니다.
   `gru_v8p2zw80` 대비 대응 차이는 다음과 같습니다.
   - `gru_v8p2z7`: 일반화 테스트 합산 −0.001 (z −0.2)로 주 조건을 넘지 못했습니다.
   - `gru_v8p2z7w`: 일반화 테스트 3개 세트 합산(820개) +0.021 (z 5.4). G_unseen_test +0.044 (z 6.8), G_multi_test +0.042 (z 5.1), G_low −0.011 (z −1.9).
     validation −0.019, val_remix −0.009, 입력 레벨 네 단계에서 같은 PESQ로 네 조건을 모두 만족해 직전 후보가 되었습니다.
     외부 잡음 코퍼스 세 개(DEMAND, ESC-50, MUSAN) 모두에서 올랐습니다 (+0.013 / +0.066 / +0.053).
5. 넓히기가 효과가 있었으므로 `gru_v8p2z7w`를 hidden 512로 한 번 더 넓혀(넓힌 직후 출력 차이 max 2.5e-7) 같은 방법으로 이어 학습한 `gru_v8p2z8w`와,
   크기는 그대로 두고 챌린지 잡음 비율(0.4 → 0.6)과 낮은 SNR(U(−15, 15) dB)을 늘린 `gru_v8p2z8c`를 비교했습니다. `gru_v8p2z7w` 대비 대응 차이:
   - `gru_v8p2z8c`: 일반화 테스트 합산 −0.011 (z −3.0)로 주 조건을 넘지 못했습니다 (선택 지표가 시작 가중치보다 오르지 않음).
   - `gru_v8p2z8w`: 일반화 테스트 3개 세트 합산(820개) +0.010 (z 3.1). G_unseen_test +0.006 (z 1.2), G_multi_test +0.025 (z 3.8), G_low +0.007 (z 1.2).
     validation +0.011 (z 2.1), val_remix +0.008 (z 2.0), 입력 레벨 네 단계에서 같은 PESQ로 네 조건과 누적 하한(`gru_v8p2z3e` 기준 validation ≥ 3.60, val_remix ≥ 3.46)을 모두 만족해 직전 후보가 되었습니다.
     다섯 세트 모두에서 `gru_v8p2z7w`보다 높거나 같은 첫 넓히기이며, 혼합(WiSE-FT)은 필요하지 않았습니다.
6. 넓히기의 이득이 줄었으므로(+0.010) 출력 형태를 바꿨습니다. 크기(0–1) 마스크는 잡음 위상을 그대로 쓰고 가려진 음성 성분을 되살릴 수 없습니다.
   그래서 `gru_v8p2z8w`에 위상 회전 φ = π · tanh(·) 출력층(`gru_v8p2z9a`), 또는 여기에 크기 보정 g = 1 + 0.5 · tanh(·) 출력층까지(`gru_v8p2z9b`) 더해
   극좌표 복소 마스크 M = m · g · e^{jφ}로 이어 학습했습니다. 새 출력층은 가중치·편향을 0으로 시작하므로 학습 직전 출력이 `gru_v8p2z8w`와 같습니다 (20개 파일 max |diff| 0).
   `gru_v8p2z8w` 대비 대응 차이:
   - `gru_v8p2z9a` (위상만): 일반화 테스트 합산 +0.010 (z 2.35), validation +0.020, val_remix +0.014로 모든 조건을 만족했지만 `gru_v8p2z9b`보다 모든 세트에서 낮습니다.
   - `gru_v8p2z9b` (위상 + 크기 보정): 일반화 테스트 3개 세트 합산(820개) +0.029 (z 5.2). G_unseen_test +0.044 (z 5.3), G_multi_test +0.046 (z 4.2), G_low +0.007 (z 0.7).
     validation +0.051 (z 8.1), val_remix +0.044 (z 7.5), 입력 레벨 네 단계에서 같은 PESQ로 네 조건과 누적 하한을 모두 만족해 직전 후보가 되었습니다.
     외부 잡음 코퍼스 세 개(DEMAND, ESC-50, MUSAN) 모두에서 올랐고 (+0.053 / +0.041 / +0.036), 혼합(WiSE-FT)은 필요하지 않았습니다.
     과목 정의 SNR은 0.94 → 0.55 dB로 내려갔습니다 (위상을 바꾸므로 출력 파형이 clean과 샘플 단위로 덜 맞음; PESQ는 모든 세트에서 오름).
7. 숨겨진 테스트의 잡음은 모두 처음 보는 종류이고, 기존 외부 잡음(DEMAND, ESC-50, MUSAN)에는 바블(카페·식당)·교통·기계 잡음이 적었습니다.
   그래서 잡음 코퍼스 세 개(WHAM!, UrbanSound8K, FSD50K eval)를 더하고 (파일·출처 단위로 학습/선택/평가 분할, 챌린지 잡음과 지문 일치 0개),
   새 코퍼스의 평가 전용 분할로 G_unseen2_test (328개)를 만들었습니다. 결과를 보기 전에 2차 승격 규칙을 숨겨진 테스트에 맞게 바꿨습니다:
   주 조건 = G_unseen_test + G_unseen2_test + G_multi_test (820개) 합산 차이 > 0, z ≥ 2; 보조 조건에 G_low 차이 ≥ −0.03 추가.
   `gru_v8p2z9b`에서 시작해 외부 잡음 비율 0.6 (`gru_v8p2z10a`)과 0.8 (`gru_v8p2z10b`)로 이어 학습했습니다. `gru_v8p2z9b` 대비 대응 차이:
   - `gru_v8p2z10b` (0.8): 합산 +0.041 (z 9.6), validation −0.005, val_remix +0.002로 모든 조건을 만족했지만 합산 평균이 `gru_v8p2z10a`보다 낮습니다 (3.0774 vs 3.0823).
   - `gru_v8p2z10a` (0.6): 합산 +0.046 (z 11.3). G_unseen_test +0.041 (z 6.2), G_unseen2_test +0.051 (z 8.3), G_multi_test +0.045 (z 4.9), G_low +0.036 (z 3.4).
     validation +0.010, val_remix +0.015, 입력 레벨 네 단계에서 같은 PESQ로 모든 조건과 누적 하한을 만족해 직전 후보가 되었습니다 (합산 평균 최고).
     가장 약한 WHAM! 바블 잡음에서 +0.062 (z 5.1), 기존 코퍼스 ESC-50 +0.064, MUSAN +0.048에서도 올랐습니다. 혼합(WiSE-FT)은 필요하지 않았습니다.
8. 팀원 브랜치 `CJY-noise-reduction`(팀 내부 코드, 출처 표기; `docs/cjy_review.md`)을 검토해 잡음 쪽 학습 아이디어를 우리 코드로 구현하고 `gru_v8p2z10a`에서 이어 학습했습니다 (`exp/r2-aug`).
   들여온 아이디어이므로 주 조건의 기준을 z ≥ 2.5로 높여 결과를 보기 전에 정했습니다. `gru_v8p2z10a` 대비:
   - `gru_v8p2z11b` (합성 바블: 다른 화자 발화 3–8개 혼합, 확률 0.15): 선택 지표가 best(6 epoch)에서도 `gru_v8p2z10a`보다 낮고 (3.1060 vs 3.1233) 이후 계속 내려가 dev 단계에서 종료했습니다 (테스트 평가 없음).
   - `gru_v8p2z11a` (합성 잡음 확률 0.15 + 잡음 스펙트럼 모양 무작위화 확률 0.5): 합산 +0.018 (z 4.8). G_unseen_test +0.022 (z 4.2), G_unseen2_test +0.013 (z 2.2), G_multi_test +0.019 (z 1.9), G_low −0.010 (z −1.1).
     validation −0.003, val_remix −0.003, 입력 레벨 네 단계에서 같은 PESQ로 모든 조건과 누적 하한을 만족해 제출 가중치로 골랐습니다.
     외부 잡음 코퍼스 여섯 개 모두에서 같거나 올랐고 (ESC-50 +0.029, MUSAN +0.021, WHAM! +0.016), 혼합(WiSE-FT)은 필요하지 않았습니다.
9. 처음 보는 잡음에서 `gru_v8p2z11a` 혼자로는 이득이 작아졌으므로 (+0.018), 다른 방식의 모델을 더했습니다 (`exp/r2-post`, `docs/exp_r2_post.md`).
   `gru_v8p2z11a`의 출력은 위상을 바꾸므로 파형이 clean과 거의 상관이 없고 (G_unseen3_dev 중앙값 상관 0.14), DNS 데이터로 학습된 공개 모델 MP-SENet (MIT)과 ZipEnhancer (Apache-2.0)의 출력은 clean과 위상이 맞습니다 (0.97, 0.96).
   두 공개 모델은 혼자서는 `gru_v8p2z11a`보다 PESQ가 낮지만 (G_unseen3_dev 2.18, 2.16 vs 2.74) 틀리는 곳이 다르므로, 세 출력의 STFT를 bin마다 고르는 작은 CNN을 PESQ 손실로 학습했습니다 (P2).
   규칙은 결과를 보기 전에 정했습니다 (2026-12-07; CLAUDE.md 2차 후처리 규칙): G_unseen3_test 대응 차이 > 0, z ≥ 2.5, 4개 테스트 세트 합산 > 0, validation ≥ −0.03, val_remix ≥ −0.02, G_low ≥ −0.03, 입력 레벨 평탄.
   학습 데이터는 챌린지 train 음성 + train 잡음 + 외부 잡음 train_pool로 만든 혼합 8,000개뿐이며, 체크포인트는 G_unseen3_dev로만 골랐습니다 (step 1000).
   `gru_v8p2z11a` 대비 대응 차이:
   - P2: G_unseen3_test +0.280 (z 26.2), 4개 세트 합산(1,148개) +0.300 (z 52.2), G_unseen_test +0.274, G_unseen2_test +0.307, G_multi_test +0.377, G_low +0.260, validation +0.154 (z 14.1), val_remix +0.170, 입력 레벨 네 단계에서 같은 PESQ (3.844). SNR은 `gru_v8p2z11a`와 같은 수준 (±0.13 dB).
   - 같은 구조로 `gru_v8p2z11a` 출력만 후처리한 P1도 통과했지만 이득이 작았습니다 (G_unseen3_test +0.036, 합산 +0.030).
   - 처음 보는 잡음 계열(CochlScene, TAU)로만 만든 G_unseen3에서 차이가 가장 크게 났고, 다른 팀의 숨은 테스트 결과로 맞춘 환산 계수로 기대 효과는 +0.21 (계열 간 0.74배) – +0.47 (계열 내 1.66배)입니다.
   - 위험: 사전학습 모델 두 개가 추가되어 추론이 느립니다 (5절). 3 s보다 긴 입력(> 6 s)이나 무음 입력은 `gru_v8p2z11a` 출력만 씁니다.
10. P2의 dev 점수는 첫 평가(step 1000)에서 가장 높았으므로 학습 난수에 따른 편차가 클 수 있습니다. 그래서 P2와 같은 방법(구조, 혼합 8,000개, 손실, 최적화, G_unseen3_dev로만 체크포인트 선택)으로 seed 1, 3, 4, 5를 더 학습하고,
   다섯 후처리 CNN의 출력 복소 STFT를 같은 가중치로 평균했습니다 (P2-ens, `exp/r2-p3`; 앙상블 선택 없음, 최소제곱 이득은 입력에만 의존하므로 공유).
   규칙은 결과를 보기 전에 정했습니다 (2026-12-10, 커밋 fb938ce, `docs/experiments/r2_p3.md`): P2 대비 G_unseen3_test 대응 차이 > 0, z ≥ 2.5, 4개 테스트 세트 합산 > 0, validation ≥ −0.03, val_remix ≥ −0.02, G_low ≥ −0.03, 입력 레벨 평탄 (범위 ≤ 0.02).
   P2 대비 대응 차이 (`exp/r2-gate3`, `logs/r2_gate3/gate.txt`):
   - P2-ens: G_unseen3_test +0.0234 (z 5.7), 4개 세트 합산(1,148개) +0.0277 (z 15.2), G_unseen_test +0.025, G_unseen2_test +0.033, G_multi_test +0.030, G_low +0.021, validation +0.015 (z 5.5), val_remix +0.018 (z 4.2), 입력 레벨 범위 0.0006. SNR 변화 ±0.01 dB.
   - 같은 규칙의 다른 후보 두 개도 통과했습니다: P3a (같은 구조, 혼합 40,000개로 학습; 합산 +0.030, validation +0.002), P3b (이득 단계 2개 추가; 합산 +0.018).
     처음 보는 잡음에서 P2-ens와 P3a는 비슷했고 (P2-ens − P3a 합산 −0.002, z −0.8), validation (+0.013, z 2.3)·val_remix (+0.015, z 3.0)에서 P2-ens가 높아 팀이 P2-ens를 골랐습니다.
   - 대가: 후처리 CNN을 5번 실행하므로 파일당 약 1.3 s (같은 입력 교대 측정) 느립니다 (5절).
   일반화 세트(`docs/r2_gen_suite.md`, `exp/r2-gen`)는 학습·선택에 쓰지 않은 잡음(gen_test 목록)과 학습 범위 밖 SNR로 만든 평가 전용 세트입니다. PESQ:

| 모델 | validation (164) | val_remix (328) | G_unseen_test (외부 잡음, 328) | G_multi_test (외부 잡음 2종 합성, 164) | G_low (−5/−10 dB, 328) | G_unseen2_test (새 외부 잡음, 328) |
|---|---|---|---|---|---|---|
| `gru_v5b` | 2.696 | 2.517 | 1.914 | 1.339 | 1.465 | – |
| `gru_v8p2z3d` + rms_norm | 3.636 | 3.487 | 2.832 | 2.226 | 2.307 | – |
| `gru_v8p2z3e` + rms_norm (이전 후보, 미제출, 예비) | 3.653 | 3.496 | 2.835 | 2.240 | 2.311 | – |
| `gru_v8p2z6a` + rms_norm (α = 1) | 3.618 | 3.469 | 3.188 | 2.756 | 2.283 | – |
| `gru_v8p2zw80` + rms_norm (α = 0.8, 제출 sub-20261129, 예비) | 3.639 | 3.491 | 3.173 | 2.741 | 2.306 | 2.802 |
| `gru_v8p2z7` + rms_norm (hidden 256, 대조군) | 3.618 | 3.474 | 3.173 | 2.752 | 2.299 | – |
| `gru_v8p2z7w` + rms_norm (hidden 384, 이전 후보, 미제출, 예비) | 3.620 | 3.482 | 3.217 | 2.783 | 2.295 | – |
| `gru_v8p2z8c` + rms_norm (hidden 384, 챌린지 잡음·낮은 SNR 확대) | 3.618 | 3.480 | 3.201 | 2.776 | 2.286 | – |
| `gru_v8p2z8w` + rms_norm (hidden 512, 직전 후보, 예비) | 3.631 | 3.490 | 3.223 | 2.809 | 2.302 | – |
| `gru_v8p2z9a` + rms_norm (hidden 512, 위상 마스크) | 3.651 | 3.505 | 3.240 | 2.814 | 2.307 | – |
| `gru_v8p2z9b` + rms_norm (hidden 512, 위상 + 크기 보정 마스크, 이전 후보 (준비했으나 제출하지 않음), 예비) | 3.682 | 3.535 | 3.266 | 2.854 | 2.309 | 2.898 |
| `gru_v8p2z10b` + rms_norm (외부 잡음 6개, 비율 0.8) | 3.677 | 3.537 | 3.307 | 2.890 | 2.328 | 2.942 |
| `gru_v8p2z10a` + rms_norm (외부 잡음 6개, 비율 0.6, 직전 후보, 예비) | 3.692 | 3.549 | 3.307 | 2.900 | 2.345 | 2.949 |
| `gru_v8p2z11a` + rms_norm (+ 합성 잡음, 잡음 스펙트럼 모양 무작위화, 제출 sub-20261203, 예비 `--z11a-only`) | 3.689 | 3.546 | 3.328 | 2.918 | 2.335 | 2.963 |
| P2 = `gru_v8p2z11a` + MP-SENet DNS + ZipEnhancer → 융합 후처리 (제출 sub-20261209) | 3.844 | 3.715 | 3.603 | 3.295 | 2.595 | 3.269 |
| **P2-ens = P2와 같은 입력 → 융합 후처리 5개 (seed 2, 1, 3, 4, 5) 복소 STFT 평균 (현재 후보)** | **3.858** | **3.733** | **3.628** | **3.325** | **2.616** | **3.302** |

### 외부 자료

출처·버전·라이선스·분할·사용처 전체 기록은 `docs/external_data.md`에 있습니다. `main.py`는 외부 데이터를 읽지 않습니다 (추론 경로 밖).
- **외부 데이터 (제출 모델 학습에 사용)**: `gru_v8p2z6a`, `gru_v8p2z7w`, `gru_v8p2z8w`, `gru_v8p2z9b`, `gru_v8p2z10a`와 제출 가중치 `gru_v8p2z11a`의 학습에 같은 방식으로 다음을 썼습니다 (`exp/r2-ext`).
  - clean 음성: LibriSpeech train-clean-100 (Panayotov et al. 2015, https://www.openslr.org/12, CC BY 4.0)의 부분 집합 7,415개 발화 / 223명 / 22.59 h
    (길이 ≥ 3 s, WADA-SNR ≥ 30 dB, 챌린지 train·validation clean과 지문 일치 없음, 화자당 최대 40개). 학습 샘플의 50 %에서 챌린지 train clean 대신 사용.
  - 잡음: DEMAND (CC BY-SA 3.0), ESC-50 (CC BY-NC 3.0), MUSAN noise (CC BY 4.0)의 **train_pool** 분할만 (`splits/gen/*_train_pool.txt`, 1,987개 파일).
    학습 샘플의 60 %에서 챌린지 train 잡음 대신 사용, SNR U(−10, 20) dB.
  - 잡음 (`gru_v8p2z10a`에서 추가): WHAM! noise (Wichern et al. 2019, CC BY-NC 4.0; 녹음 장소가 겹치지 않는 공식 tr/cv/tt 분할 그대로), UrbanSound8K v1.0.0 (Salamon et al. 2014, CC BY-NC 4.0; street_music 제외),
    FSD50K v1.0 eval 세트 (Fonseca et al. 2022, 데이터셋 CC BY 4.0, 클립별 CC0 / CC BY / CC BY-NC / Sampling+; 음성·음악 라벨 클립 제외)의 **train_pool** 분할만.
    여섯 코퍼스 train_pool 합계 16,219개 파일 (`nrc_ext_z10` 패키지), 학습 샘플의 60 %에서 챌린지 train 잡음 대신 사용 (코퍼스 균등, 각 10 %).
    챌린지 잡음과 지문 일치 0개; 기존 코퍼스와 freesound 중복인 1,308개 파일은 제외했습니다 (`splits/gen/excluded_new.txt`, `exp/r2-ext`).
  - 분할과 용도: train_pool = 학습, gen_dev (gen_unseen_dev, gen_multi_dev, gen_unseen2_dev) = 체크포인트 선택과 α 선택, gen_test (G_unseen_test, G_unseen2_test, G_multi_test, G_low) = 최종 승격 판정 전용 (학습·선택에 사용하지 않음).
    세 분할은 파일 단위로 겹치지 않으며 로더가 이를 검사합니다 (`nrc.data.extpool.check_noise_rels`).
  - 합성 잡음 (`gru_v8p2z11a`에서 추가): 파일 없이 학습 중에 수식으로 생성하므로 새 외부 데이터는 없습니다. 팀원 브랜치 `CJY-noise-reduction`(commit e1ce987)의 아이디어를
    우리 코드(`src/nrc/data/synth.py`, `exp/r2-aug`)로 구현했습니다 (출처: `docs/external_data.md`, `docs/references.md`).
  - 챌린지 validation은 체크포인트 선택에만 썼습니다. 챌린지 clean 음성은 학습 목표와 평가에만 썼습니다.
- **공개 코드 (학습에만 사용)**: torch-pesq (audiolabs, 0.1.2, MIT 라이선스)의 `PesqLoss`를 미분 가능한 PESQ 손실로 썼고,
  torch-pesq가 쓰는 TorchAudio 함수(`Spectrogram`, `lfilter`, `Resample`)는 순수 torch로 다시 구현했습니다 (`src/nrc/tpesq.py`, `exp/r2-dpesq`).
  둘 다 추론 경로에 없으며 `requirements.txt`에도 없습니다 (`scripts/e2e_check.py`가 확인).
- **사전학습 가중치 (P2에서 사용, 고정, 추가 학습 없음)**: 코드는 순수 PyTorch로 저장소에 포함했습니다 (`src/nrc/ext/`, 모델별 `LICENSE`, `SOURCE.md`에 원본과 바꾼 곳 기록). 추론 중 다운로드는 없습니다.
  - MP-SENet (Lu et al. 2023), https://github.com/yxlu-0102/MP-SENet commit 89932cf, MIT 라이선스, `best_ckpt/g_best_dns` (DNS Challenge 데이터로 학습) → `weights/mpsenet_dns.pt` (9.1 MB).
  - ZipEnhancer (Wang et al. 2025), ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`, 코드 modelscope 1.20.1, Apache-2.0 → `weights/zipenhancer.pt` (8.3 MB).
  - 두 파일은 원본 체크포인트의 `generator` state_dict를 그대로 옮긴 것입니다 (텐서 비트 단위 동일, `scripts/convert_ext_weights.py`, `torch.load(..., weights_only=True)`).
  - `gru_v8p2z11a`까지의 가중치는 사전학습 가중치 없이 챌린지 train split으로 처음부터 학습한 `gru_v5b`에서 이어서 학습했습니다.
- **P2 후처리 학습 데이터**: 챌린지 train clean 음성 + 챌린지 train 잡음 + 외부 잡음 6개 코퍼스의 train_pool로 만든 3 s 혼합 8,000개 (CochlScene, TAU는 쓰지 않아 G_unseen3가 처음 보는 잡음으로 남음). validation·dev·test 음성은 학습에 쓰지 않았습니다.
- 가중치 파일은 각각 9.5 MB (hidden 384인 `gru_v8p2z7w`는 19.2 MB, hidden 512인 `gru_v8p2z8w`는 33.1 MB, `gru_v8p2z9b`, `gru_v8p2z10a`와 `gru_v8p2z11a`는 35.1 MB; P2의 `mpsenet_dns.pt` 9.1 MB, `zipenhancer.pt` 8.3 MB, `post_p2.pt` 0.66 MB; P2-ens의 `post_p2_s1.pt`, `post_p2_s3.pt`, `post_p2_s4.pt`, `post_p2_s5.pt` 각 0.66 MB; 모두 50 MB 미만)로 Git LFS 없이 일반 파일로 커밋했습니다.

### 1. 실행 환경

- Python 3.12, CPU만 사용 (GPU 불필요), 추론 중 인터넷 다운로드 없음 (가중치는 저장소에 포함).
- 조교 환경(Python 3.12 conda, `torch 2.15.0+cpu`, `pesq 0.0.4`)과 같은 `torch==2.15.0` (CPU 빌드)로 고정했습니다.
- 확인 (2026-12-13, P2-ens): 새 clone (코드 커밋 4be9e6a 내보내기) + 새 pip venv (Python 3.12.16, `torch 2.15.0+cpu`, `torch_pesq`/`torchaudio` 없음)에서 `python main.py`가 validation 164개를 실패·클리핑 없이 처리 (PESQ 3.8575, SNR −0.016 dB),
  출력 164개 전부 개발 환경 `torch 2.14.1+cpu` 출력과 **바이트 단위로 동일**, 견고성 검사 23개 사례 PASS, 조교 공지 체크리스트 8항목 PASS (`scripts/e2e_check.py`, `logs/r2_promote/e2e_p2ens.log`).
- 확인 (2026-12-09, P2): 새 clone + 새 pip venv (`torch 2.15.0+cpu`, `torch_pesq`/`torchaudio` 없음)에서 `python main.py`가 validation 164개를 실패·클리핑 없이 처리했고,
  개발 환경 `torch 2.14.1+cpu` 출력과 앞 20개 파일이 **바이트 단위로 동일**, 견고성 검사 23개 사례 PASS, 조교 공지 체크리스트 8항목 PASS (`scripts/e2e_check.py`, `logs/r2_promote/e2e_p2.log`).
- 확인 (2026-11-18, Windows 11, Python 3.12.16): 새 pip venv의 `torch 2.15.0+cpu`와 개발 환경 `torch 2.14.1+cpu`의 `main.py` 출력이 validation 164개 파일 전부 **바이트 단위로 동일**.

### 2. 패키지 및 설치

```bash
git checkout r2-prep
python -m venv .venv
.venv\Scripts\activate          # Windows 명령 프롬프트(cmd)
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/Scripts/activate    # Windows Git Bash (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` (`main.py` 실행용, 버전 고정): `numpy==2.5.4`, `scipy==1.18.1`, `soundfile==0.14.0`, `pyyaml==6.0.3`, `torch==2.15.0`
(`--extra-index-url https://download.pytorch.org/whl/cpu`, Windows/Linux에서는 `2.15.0+cpu` 설치, macOS는 PyPI 휠로 대체).
채점용 `pesq==0.0.4`와 평가 도구는 `requirements-dev.txt`, 학습 환경은 `dl-main`의 `environment.yml`에 있습니다 (추론에는 불필요).

### 3. 모델 및 가중치 경로

- **제출 모델 P2-ens** (`p2_ens`, 설정 `configs/submission.yaml` = `configs/post/p2_ens.yaml`, 코드는 P2와 같은 `src/nrc/methods/p2_fusion.py`): 아래 P2의 ①–③은 그대로이고,
  ④를 같은 구조의 후처리 CNN 5개 (`weights/post_p2.pt` (seed 2), `weights/post_p2_s1.pt`, `weights/post_p2_s3.pt`, `weights/post_p2_s4.pt`, `weights/post_p2_s5.pt`; 각 171,093 파라미터, 0.66 MB)로 각각 실행해
  출력 복소 STFT Y를 같은 가중치로 평균한 뒤 ISTFT를 한 번 합니다 (`postfilt.enhance_ens`). 출력 레벨·피크 제한·예외 처리는 P2와 같습니다.
- **P2** (sub-20261209; `src/nrc/methods/p2_fusion.py`, 설정 `configs/post/p2_fusion.yaml`): 입력 x에 대해
  ① z = `gru_v8p2z11a` + `rms_norm` (아래), ② m = MP-SENet DNS (`src/nrc/ext/mpsenet`, RMS 정규화 → 압축 크기·위상 STFT 400/100 → 모델 → ISTFT, 16-bit 양자화),
  ③ q = ZipEnhancer (`src/nrc/ext/zipenhancer`, `audio_norm` → 같은 STFT → 모델 → ISTFT, 16-bit 양자화),
  ④ 후처리 CNN (`src/nrc/models/postfilt.py`, `weights/post_p2.pt`, 171,093 파라미터): x와 세 출력을 STFT (512/128 Hann) 하고 각 출력을 크기 기준 최소제곱 이득으로 x에 맞춘 뒤,
  log 크기 특징으로 3x3 팽창 Conv2d 9층 (48채널, PReLU, 잔차)이 bin마다 softmax 융합 가중치 3개와 이득 2·sigmoid ∈ [0, 2]를 냅니다. Y = 이득 × Σ 가중치 × 출력 → ISTFT → `gru_v8p2z11a` 출력 레벨로 맞춤, 피크 0.99 제한.
  모든 모델은 첫 파일 전에 한 번 읽고 (`torch.load(..., weights_only=True)`), CPU 4스레드로 파일을 하나씩 처리합니다. 사전학습 모델 출력은 학습·채점 때와 같게 16-bit로 양자화합니다.
  모두 0인 입력이나 6 s보다 긴 입력, 또는 사전학습·후처리 단계의 오류는 `gru_v8p2z11a` 출력 z를 그대로 씁니다 (화면에 한 줄 출력).
- `gru_v8p2z11a` (P2의 ① 단계이자 예비 `--z11a-only`) — `gru_v8p2z10a`, `gru_v8p2z9b`와 같은 구조(파라미터 9,202,965개 (9.20M); 설정 `mask_type: polar`, `polar_gain: true`)이며, `gru_v8p2z10a`(`gru_v8p2z9b`를 외부 잡음 코퍼스 6개로 넓힌 잡음 풀에서 이어 학습, 4절 17단계)에 잡음 쪽 증강 두 가지를 더해 같은 손실로 이어 학습한 가중치입니다 (4절 18단계). 증강은 학습에만 쓰며 추론 경로는 `gru_v8p2z10a`와 같습니다.
- `gru_v8p2z9b` — `gru_v8p2z8w`(hidden 512)와 같은 Conv2d 전단 + BiGRU에 출력층 두 개를 더한 극좌표 복소 마스크 모델입니다.
  기존 sigmoid 크기 마스크 m은 그대로 두고, 위상 회전 φ = π · tanh(Linear(2H → F)), 크기 보정 g = 1 + 0.5 · tanh(Linear(2H → F)) ∈ (0.5, 1.5)를 더해
  향상 STFT = m · g · e^{jφ} × 잡음 STFT로 계산합니다. 두 출력층은 가중치·편향을 0으로 시작하므로(φ = 0, g = 1) 학습 직전 출력이 `gru_v8p2z8w`와 같고, 여기서 같은 외부 데이터·손실로 이어 학습했습니다 (4절 16단계).
  복소 마스크 아이디어는 Williamson, Wang & Wang 2016 (complex ratio mask)을 따르되, 크기 마스크에서 함수 보존으로 이어 학습할 수 있도록 극좌표 형태로 바꿨습니다.
- `gru_v8p2z8w` — `gru_v5b`와 같은 구조에서 BiGRU 방향당 hidden만 256 → 512로 넓힌 모델입니다 (파라미터 8,676,115개 (8.68M)).
  시작 가중치는 `gru_v8p2z7w`(hidden 384)를 같은 함수 보존 방식으로 넓힌 것이며 (`scripts/widen_gru.py --hidden 512 --seed 11`), 같은 외부 데이터·손실로 이어 학습했습니다 (4절 15단계).
- `gru_v8p2z7w` — 당시 제출 가중치 `gru_v8p2zw80`(sub-20261129)을 함수 보존 방식으로 넓힌 것입니다 (Net2Net, Chen et al. 2016의 변형: 기존 유닛 복사, 새 유닛의 입력 가중치는 표준편차 1e-2 무작위, 새 유닛에서 나가는 가중치는 모두 0;
  `scripts/widen_gru.py`, `exp/r2-ext`). 여기서 `gru_v8p2z6a`와 같은 외부 데이터·손실로 이어 학습했습니다 (4절 14단계).
- 시작 가중치 `gru_v8p2zw80` — 같은 구조의 두 가중치 `gru_v8p2z3e`(0.2)와 `gru_v8p2z6a`(0.8)를 파라미터·정규화 버퍼 단위로 선형 혼합한 가중치입니다 (WiSE-FT, `scripts/wise_ft.py`, 추가 학습 없음).
  `gru_v8p2z3e`는 `gru_v5b`와 같은 구조(Conv2d 전단 + 양방향 GRU(BiGRU) 크기(magnitude) 마스크 추정기, 파라미터 2,373,651개 (2.37M))이며,
  `gru_v5b` 가중치를 미분 가능한 PESQ 손실로 미세조정(fine-tuning)한 `gru_v8p2` → `gru_v8p2x` → `gru_v8p2y` → `gru_v8p2z2`(학습 시 `rms_norm` + 동적 혼합) → `gru_v8p2z3b`(clean 음성 쪽 증강: 속도 변환 + 무작위 EQ, 화자 다양성) → `gru_v8p2z3d`(더 강한 증강)를
  같은 손실로, clean 쪽 증강을 한 번 더 강하게(확률·범위 확대) 해서 더 학습한 가중치이고, `gru_v8p2z6a`는 `gru_v8p2z3e`를 외부 음성·잡음으로 이어 학습한 가중치입니다 (아래 4절). 증강은 학습에만 쓰며 추론 경로에는 없습니다.
- 혼합 재현: `python scripts/wise_ft.py --a weights/gru_v8p2z3e.pt --b weights/gru_v8p2z6a.pt --alpha 0.8 --out weights/gru_v8p2zw80.pt` (α 0 / 1이 두 원본과 출력까지 바이트 단위로 같음을 `--sanity 20`으로 확인).
- 가중치: `weights/gru_v8p2z11a.pt` (35.1 MB, SHA-256 `23de5ec475a223b8…`). 텐서와 기본형(str/int/float/dict)만 담긴 체크포인트이며
  `torch.load(path, map_location="cpu", weights_only=True)`로 읽습니다 (`src/nrc/models/gru_mask.py`의 `load_weights`; `torch 2.15.0+cpu`에서 확인).
- 추론 설정: `configs/submission.yaml` (= `configs/dl/gru_v8p2z11a.yaml`). 가중치 경로는 저장소 폴더 기준 상대 경로입니다. 모델 크기(hidden 등)와 마스크 형태(`mask_type`, `polar_gain`)는 체크포인트의 `model_cfg`에서 읽습니다.
- **입력 레벨 모드 `rms_norm`** (`level_norm: true`, `level_mode: rms_norm`, `target_rms: 0.079130`):
  파일 전체 RMS로 이득 g = `target_rms` / max(RMS(noisy), 1e-6)를 구하고, g × noisy를 모델에 넣습니다.
  출력은 정규화된 레벨 그대로 저장합니다 (역이득 없음). 출력 피크가 0.99를 넘으면 파일 전체를 피크 0.99로 줄입니다.
  `target_rms` 0.079130 (−22.03 dBFS)은 train noisy 1296개 파일의 파일 전체 RMS 중앙값입니다 (`scripts/rms_target.py`, 한 번 계산해 설정에 저장).
  PESQ는 레벨에 무관하고 입출력 규칙은 샘플링 주파수·채널 수·샘플 수만 고정하므로, 출력 레벨은 자유롭게 정할 수 있습니다.
  이 모드에서는 모델 입력이 입력 레벨과 무관해집니다. 그래서 입력 이득 −30/−20/−10/0 dB에서 모두 같은 PESQ (3.689)가 나옵니다.
  `gru_v8p2z3e`, `gru_v8p2z6a`, `gru_v8p2z7w`, `gru_v8p2z8w`, `gru_v8p2z9b`, `gru_v8p2z10a`, `gru_v8p2z11a` 모두 학습 때도 같은 `rms_norm`을 적용했으므로 (입력 이득 증강 없음) 이 모드로만 사용합니다.
- 예비(fallback): 직전 후보 `gru_v8p2z10a` + `rms_norm` (`configs/dl/gru_v8p2z10a.yaml`, `weights/gru_v8p2z10a.pt`, validation PESQ 3.6920 / SNR −0.01 dB)와 `gru_v5b` (`configs/dl/gru_v5b_off.yaml`, `weights/gru_v5b.pt`, validation PESQ 2.6962 / SNR 16.81 dB).
  그 외 이전 후보 `gru_v8p2z9b` + `rms_norm` (`configs/dl/gru_v8p2z9b.yaml`, `weights/gru_v8p2z9b.pt`, validation PESQ 3.6819 / SNR 0.55 dB), `gru_v8p2z8w` + `rms_norm` (`configs/dl/gru_v8p2z8w.yaml`, `weights/gru_v8p2z8w.pt`, validation PESQ 3.6309 / SNR 0.94 dB), `gru_v8p2z7w` + `rms_norm` (`configs/dl/gru_v8p2z7w.yaml`, `weights/gru_v8p2z7w.pt`, validation PESQ 3.6202 / SNR 1.04 dB), `gru_v8p2zw80` + `rms_norm` (`configs/dl/gru_v8p2zw80.yaml`, `weights/gru_v8p2zw80.pt`, validation PESQ 3.6393 / SNR 1.06 dB), `gru_v8p2z3e` + `rms_norm` (`configs/dl/gru_v8p2z3e.yaml`, `weights/gru_v8p2z3e.pt`, validation PESQ 3.6534 / SNR 1.21 dB), `gru_v8p2z3d` + `rms_norm` (`configs/dl/gru_v8p2z3d.yaml`, `weights/gru_v8p2z3d.pt`, validation PESQ 3.6359 / SNR 1.24 dB),
  `gru_v8p2z3b` + `rms_norm` (`configs/dl/gru_v8p2z3b.yaml`, `weights/gru_v8p2z3b.pt`, validation PESQ 3.6063 / SNR 1.28 dB),
  `gru_v8p2z2` + `rms_norm` (`configs/dl/gru_v8p2z2.yaml`, `weights/gru_v8p2z2.pt`, validation PESQ 3.5452 / SNR 1.35 dB),
  `gru_v8p2y` + `rms_norm` (`configs/dl/gru_v8p2y_rmsn.yaml`, `weights/gru_v8p2y.pt`, validation PESQ 3.5077 / SNR 1.88 dB),
  `weights/gru_v8p2z6a.pt` (`configs/dl/gru_v8p2z6a.yaml`, 혼합의 α = 1 쪽, validation PESQ 3.6179), `weights/gru_v8p2x.pt` (`configs/dl/gru_v8p2x_rmsn.yaml`, validation PESQ 3.4867), `weights/gru_v8p2.pt` (`configs/dl/gru_v8p2.yaml`, validation PESQ 3.3983)도 저장소에 남아 있습니다.
  되돌릴 때는 해당 설정 파일의 `method`/`params`를 `configs/submission.yaml`에 그대로 복사합니다.
- 추론 코드는 `rms_norm` 모드 추가, 모델 파라미터 상한(`MAX_PARAMS`, 5M → 10M; `gru_v8p2z11a` = 9.20M), 설정으로 켜는 마스크 형태 옵션(`mask_type` `crm`/`polar`, `polar_gain`; 기본값은 꺼짐) 외에는 `gru_v5b`와 같습니다.
  레벨 정규화를 끈 경우의 출력은 바이트 단위로 동일함을 확인했고, 마스크 옵션을 넣은 뒤에도 `gru_v8p2z8w` 출력은 바뀌지 않습니다 (20개 파일 max |diff| 0, `exp/r2-ext`의 `scripts/r2_polar_check.py`).
- 구현: `src/nrc/models/gru_mask.py` (모델), `src/nrc/methods/gru_mask.py` (추론), `main.py` (입출력).
- 처리 과정: 잡음 음성 → STFT (n_fft 512, hop 128, periodic Hann) → log1p 크기 + 주파수 bin별 정규화 →
  Conv2d 2층 (16채널, 3x3, 주파수 방향 stride 2, GroupNorm) → BiGRU 2층 (방향당 hidden 512; `gru_v8p2z7w`는 384, `gru_v8p2zw80` 이전은 256) →
  Linear 세 개: sigmoid 크기 마스크 m, 위상 회전 φ = π · tanh(·), 크기 보정 g = 1 + 0.5 · tanh(·) →
  m · g · e^{jφ} × 잡음 STFT → ISTFT (입력과 같은 길이). `gru_v8p2z8w` 이전 모델은 m × 잡음 STFT (잡음 위상 그대로)입니다.

### 4. 학습 설정 (seed, epoch, 주요 설정)

학습과 추론은 분리되어 있습니다. 학습 코드(`scripts/train.py`, `src/nrc/losses.py`, `src/nrc/data/`, `notebooks/colab_train.ipynb`)는 `dl-main` 브랜치에 있고,
`r2-prep`에는 추론 코드와 학습된 가중치만 있습니다. 1–11단계는 챌린지 train split만, 12단계는 여기에 외부 음성·잡음(위 "외부 자료")을 더해 학습했습니다 (사전학습 모델 없음,
validation은 체크포인트 선택에만 사용, clean 음성은 학습 목표·평가에만 사용). 학습 환경: Google Colab T4 GPU.

제출 가중치 `gru_v8p2z11a`는 17단계 `gru_v8p2z10a`(16단계 `gru_v8p2z9b`를 외부 잡음 코퍼스 6개로 이어 학습)에 합성 잡음·잡음 스펙트럼 모양 무작위화를 더해 18단계에서 이어 학습한 것입니다.
1–4단계는 `gru_v5b` 학습(`dl-main`)이고, 5–7단계는 미분 가능한 PESQ 미세조정(`exp/r2-dpesq`), 8단계는 같은 미세조정에 학습 시 `rms_norm`과 동적 혼합을 더한 것,
9단계는 여기에 clean 쪽 증강(속도 변환 + 무작위 EQ)을 더한 것, 10단계와 11단계는 그 증강을 차례로 더 강하게 한 것입니다 (8–11단계 `exp/r2-dmix`).
각 단계는 이전 단계의 best 가중치에서 시작합니다 (가중치 + 정규화 버퍼, optimizer/scheduler는 새로 생성).

| 단계 | 설정 파일 (`dl-main`) | 시작 가중치 | 손실 | lr | 최대 epoch | 실제 학습 epoch | 선택 epoch (val PESQ) |
|---|---|---|---|---|---|---|---|
| 1 | `configs/dl/gru_v2b.yaml` | 무작위 초기화 | 압축 크기 손실 (cmag) | 1e-3 | 150 | 150 | 148 (2.5051) |
| 2 | `configs/dl/gru_v3b.yaml` | `gru_v2b.pt` | cmag + 0.5 × MR-STFT | 3e-4 | 100 | 92 (조기 종료) | 76 (2.5885) |
| 3 | `configs/dl/gru_v4b.yaml` | `gru_v3b.pt` | cmag + 0.5 × MR-STFT + 0.1 × (−SI-SDR) | 2e-4 | 100 | 64 (조기 종료) | 48 (2.6796) |
| 4 | `configs/dl/gru_v5b.yaml` | `gru_v4b.pt` | cmag + 0.5 × MR-STFT + 0.3 × (−SI-SDR) | 2e-4 | 100 | 24 (조기 종료) | 8 (2.6962) |
| 5 | `configs/dl/gru_v8p2.yaml` (`exp/r2-dpesq`) | `gru_v5b.pt` | 0.2 × cmag + 0.32 × PESQ 손실 (torch-pesq) | 5e-5 (고정) | 100 | 100 | 99 (3.3983) |
| 6 | `configs/dl/gru_v8p2x.yaml` (`exp/r2-dpesq`) | `gru_v8p2.pt` | 5단계와 같음 | 5e-5 (고정) | 200 | 200 | 194 (3.4875) |
| 7 | `configs/dl/gru_v8p2y.yaml` (`exp/r2-dpesq`) | `gru_v8p2x.pt` | 5단계와 같음 (입력 이득 증강만 변경) | 5e-5 (고정) | 200 | 183 (조기 종료) | 153 (3.5081) |
| 8 | `configs/dl/gru_v8p2z2.yaml` (`exp/r2-dmix`) | `gru_v8p2y.pt` | 5단계와 같음 (학습 시 `rms_norm` + 동적 혼합) | 5e-5 (고정) | 200 | 147 (조기 종료) | 117 (3.5452) |
| 9 | `configs/dl/gru_v8p2z3b.yaml` (`exp/r2-dmix`) | `gru_v8p2z2.pt` | 5단계와 같음 (8단계 + 속도 변환 + 무작위 EQ) | 5e-5 (고정) | 200 | 200 | 179 (3.6063) |
| 10 | `configs/dl/gru_v8p2z3d.yaml` (`exp/r2-dmix`) | `gru_v8p2z3b.pt` | 5단계와 같음 (9단계보다 강한 속도 변환 + 무작위 EQ) | 5e-5 (고정) | 200 | 169 (조기 종료) | 139 (3.6359) |
| 11 | `configs/dl/gru_v8p2z3e.yaml` (`exp/r2-dmix`) | `gru_v8p2z3d.pt` | 5단계와 같음 (10단계보다 강한 속도 변환 + 무작위 EQ) | 5e-5 (고정) | 200 | 134 (조기 종료) | 104 (3.6534) |
| 12 | `configs/dl/gru_v8p2z6a.yaml` (`exp/r2-ext`) | `gru_v8p2z3e.pt` | 5단계와 같음 (외부 음성·잡음 혼합 + 11단계 증강) | 5e-5 (고정) | 300 | 300 | 298 (선택 지표 3.0809; validation 3.6179) |
| 13 | `configs/dl/gru_v8p2zw80.yaml` (`exp/r2-ext`) | `gru_v8p2z3e.pt` + `gru_v8p2z6a.pt` | 학습 없음: 0.2 × 11단계 + 0.8 × 12단계 (WiSE-FT) | – | – | – | α = 0.8 (3.6393) |
| 14 | `configs/dl/gru_v8p2z7w.yaml` (`exp/r2-ext`) | `gru_v8p2zw80_w384.pt` (13단계를 hidden 384로 확장) | 12단계와 같음 | 5e-5 (고정) | 300 | 188 (조기 종료) | 148 (선택 지표 3.0993; validation 3.6202) |
| 15 | `configs/dl/gru_v8p2z8w.yaml` (`exp/r2-ext`) | `gru_v8p2z7w_w512.pt` (14단계를 hidden 512로 확장) | 12단계와 같음 | 5e-5 (고정) | 300 | 112 (조기 종료) | 72 (선택 지표 3.1202; validation 3.6309) |
| 16 | `configs/dl/gru_v8p2z9b.yaml` (`exp/r2-ext`) | `gru_v8p2z8w.pt` (위상·크기 보정 출력층 0 초기화 추가) | 12단계와 같음 (cmag는 m · g · \|X\|에 적용) | 5e-5 (고정) | 300 | 146 (조기 종료) | 106 (선택 지표 3.1688; validation 3.6819) |
| 17 | `configs/dl/gru_v8p2z10a.yaml` (`exp/r2-ext`) | `gru_v8p2z9b.pt` | 16단계와 같음 (외부 잡음 6개 코퍼스, 비율 0.6; 선택 지표에 gen_unseen2_dev 추가) | 5e-5 (고정) | 300 | 242 (조기 종료) | 202 (선택 지표 3.1233; validation 3.6920) |
| 18 | `configs/dl/gru_v8p2z11a.yaml` (`exp/r2-aug`) | `gru_v8p2z10a.pt` | 17단계와 같음 (+ 합성 잡음 0.15, 잡음 스펙트럼 모양 무작위화 0.5) | 5e-5 (고정) | 300 | 102 (조기 종료) | **62 (선택 지표 3.1359; validation 3.6893)** |
| P2 | `configs/post/p2.yaml` (`exp/r2-post`, `scripts/train_post.py`) | `gru_v8p2z11a`, MP-SENet DNS, ZipEnhancer 고정; 후처리 CNN은 무작위 초기화 (헤드 0, 융합 편향 (3, 0, 0)) | −torch-pesq (PESQ 손실만) | 3e-4 → 3e-5 cosine | 16,000 step (batch 8, 혼합 8,000개 16회) | 16,000 | **step 1000 (G_unseen3_dev 2.987; validation 참고)** |
| P2-ens 구성원 | `configs/post/p2ens.yaml` (`exp/r2-p3`, `scripts/train_post.py --seed`) | P2와 같음 (seed 1, 3, 4, 5; P2 = seed 2) | P2와 같음 | P2와 같음 | 16,000 step 상한, 1,000 step마다 평가, 3회 연속 개선 없으면 조기 종료 | – | **seed 1: step 4000 (2.996), seed 3: 3000 (2.992), seed 4: 1000 (2.993), seed 5: 1000 (3.001)** (G_unseen3_dev) |

공통 설정: seed 0 (1–9단계; 10·11단계는 앞 단계와 다른 증강 난수를 쓰도록 각각 seed 2, 3, `numpy.random.default_rng(seed)` + `torch.manual_seed(seed)`), batch size 16 (3 s 구간), Adam, grad clip 5.0,
크기 압축 지수 0.3, MR-STFT 해상도 256/512/1024 (hop 64/128/256), 2 epoch마다 validation 전체 PESQ로 평가,
ReduceLROnPlateau (factor 0.5, patience 3회, 최소 lr 1e-5), 조기 종료 = 8회 연속(16 epoch) validation PESQ 향상 없음 (2–4단계).
데이터 증강 (train 쌍 재조합): 확률 0.5로 원본 쌍, 나머지는 임의의 train clean + 임의의 train 잡음(noisy − clean, 무작위 순환 이동·부호)을 SNR U(−5, 20) dB로 혼합;
입력 이득 U(−30, +6) dB (1단계, 모든 샘플) / 2–4단계는 확률 0.5로 U(−30, +6) dB, 아니면 U(−6, +3) dB; clean 목표에 같은 이득, 피크 0.99 제한.
5–6단계도 4단계와 같은 데이터 증강(같은 재조합 배치 흐름)을 씁니다. 7단계는 입력 이득만 모든 샘플(원본 쌍 포함)에 U(−40, +6) dB 하나로 바꿨습니다 (clean·잡음 같은 이득, 피크 0.99 제한).
8단계는 원본 쌍과 입력 이득 증강을 쓰지 않고 모든 샘플을 동적 혼합으로 만든 뒤 `rms_norm`을 적용합니다 (아래).
9단계는 8단계와 같은 데이터 흐름에서, 혼합 전에 clean 음성에 속도 변환과 무작위 EQ를 적용합니다 (아래). 10·11단계는 9단계와 같고 증강 확률·범위만 넓혔습니다 (아래).
선택 가중치까지의 누적 학습량: 148 + 76 + 48 + 8 + 99 + 194 + 153 + 117 + 179 + 139 + 104 = 1265 epoch (`gru_v8p2z3e`), 여기에 12단계 298 epoch (`gru_v8p2z6a`, 81 step/epoch), 13단계 혼합 후 14단계 148 epoch (`gru_v8p2z7w`, 81 step/epoch), 15단계 72 epoch (`gru_v8p2z8w`, 81 step/epoch), 16단계 106 epoch (`gru_v8p2z9b`, 81 step/epoch), 17단계 202 epoch (`gru_v8p2z10a`, 81 step/epoch), 18단계 62 epoch (`gru_v8p2z11a`, 81 step/epoch). GPU 학습은 cuDNN 비결정성 때문에 같은 seed로도 비트 단위 재현은 보장되지 않습니다.

**5–11단계: 미분 가능한 PESQ 미세조정 (`gru_v8p2`, `gru_v8p2x`, `gru_v8p2y`, `gru_v8p2z2`, `gru_v8p2z3b`, `gru_v8p2z3d`, `gru_v8p2z3e`)**

- 방법: 평가 지표 PESQ(ITU-T P.862)의 청각 모델(Bark 대역 변환, 음량 압축, 대칭·비대칭 disturbance)을 미분 가능하게 구현한
  torch-pesq (audiolabs, 0.1.2, MIT 라이선스)의 `PesqLoss`를 학습 손실로 사용했습니다. torch-pesq가 쓰는 torchaudio 함수
  (`Spectrogram`, `lfilter`, `Resample`)는 `torch 2.15.0`용 torchaudio 빌드가 없어 같은 결과를 내는 순수 torch 구현(`src/nrc/tpesq.py`, `exp/r2-dpesq`)으로 바꿨습니다.
  학습 전에 torch-pesq MOS와 `pesq 0.0.4` 점수의 일치를 확인했습니다 (validation + val_remix 492개 파일, 파일별 Pearson 0.997, 개선량 Spearman 0.996).
- 손실: 0.2 × cmag + 0.32 × (0.1 × d_symm + 0.0309 × d_asymm). 0.32는 `gru_v5b` 초기 가중치에서 PESQ 항과 기존 회귀 손실의
  파라미터 기울기 크기가 같아지도록 정한 값입니다 (8개 배치 평균 비율 0.3186).
- 설정: 시작 가중치 `weights/gru_v5b.pt` (optimizer 새로 생성), Adam lr 5e-5 (고정, scheduler 없음), grad clip 5.0, batch 16, seed 0,
  최대 100 epoch, 매 epoch validation 전체 PESQ(`pesq 0.0.4`, 16-bit 출력)로 best 선택, 조기 종료 20 epoch (발동하지 않음, 100 epoch 완료, best = 99 epoch).
  Colab T4 GPU에서 epoch당 약 9 s + 검증 약 19 s.
- **SNR과 PESQ의 교환**: PESQ 손실은 출력의 절대 레벨과 위상을 제약하지 않습니다. 그래서 PESQ는 크게 오르지만 과목 정의 SNR은
  `gru_v5b` 16.81 dB에서 4.48 dB로 떨어집니다 (입력 9.63 dB보다도 낮음). 대회 목표가 PESQ-WB이므로 의도적으로 SNR을 PESQ와 바꿨습니다.
- 일반화 확인 (5단계): 체크포인트 선택에 쓰지 않은 val_remix에서도 `gru_v5b` 대비 +0.721 (z 35.1)을 얻었습니다.
- 6단계 (`gru_v8p2x`): `gru_v8p2`에서 시작해(optimizer 새로 생성) 같은 손실·설정으로 최대 200 epoch, 조기 종료 30 epoch로 학습했습니다.
  조기 종료는 발동하지 않았고 best는 194 epoch입니다.
  - 5단계 대비: val_remix +0.107 (z 12.1), validation +0.089.
  - SNR은 더 떨어졌습니다 (레벨 정규화 끔 2.91 dB, `rms_norm` 2.24 dB).
  - 레벨 정규화를 끄면 −30 dB 입력에서 2.640으로 떨어집니다. 그래서 3절의 `rms_norm` 모드와 함께 사용합니다.
- 7단계 (`gru_v8p2y`): `gru_v8p2x`에서 시작해(optimizer 새로 생성) 같은 손실로 최대 200 epoch, 조기 종료 30 epoch로 학습했습니다.
  입력 이득 증강만 U(−40, +6) dB (모든 샘플)로 넓혔습니다. 183 epoch에서 조기 종료했고 best는 153 epoch입니다 (train64 4.0666, 차이 0.56으로 6단계와 같음).
  - 6단계 + `rms_norm` 대비 (둘 다 `rms_norm`): validation +0.0210 (z 5.6), val_remix +0.0180 (z 5.7).
  - SNR은 조금 더 떨어졌습니다 (`rms_norm` 1.88 dB). 레벨 정규화를 끄면 −30 dB에서 2.607이므로 계속 `rms_norm`과 함께 사용합니다.
- 8단계 (`gru_v8p2z2`): `gru_v8p2y`에서 시작해(optimizer 새로 생성) 같은 손실로 최대 200 epoch, 조기 종료 30 epoch로 학습했습니다.
  147 epoch에서 조기 종료했고 best는 117 epoch입니다 (train64 4.0261, 차이 0.48로 7단계 0.56보다 작음).
  - 학습 시 `rms_norm`: 추론과 같이 g = 0.079130 / RMS(noisy)를 noisy와 clean 목표에 함께 곱합니다 (입력 이득 증강 없음). validation도 같은 정규화로 평가합니다.
  - 동적 혼합 (Zeghidour & Grangier 2021): 모든 샘플을 임의의 train clean + 다른 임의의 train 파일의 잡음(noisy − clean, 무작위 순환 이동)으로 새로 만듭니다.
    확률 0.2로 두 번째 잡음을 첫 잡음 대비 U(−10, 0) dB로 더하고, 전체 잡음 기준 SNR U(−5, 20) dB로 혼합합니다 (피크 0.99 제한 후 `rms_norm`).
  - 7단계 + `rms_norm` 대비: validation +0.0375 (z 6.5), val_remix +0.0432 (z 11.1). SNR은 1.35 dB로 더 떨어졌습니다.
- 9단계 (`gru_v8p2z3b`): `gru_v8p2z2`에서 시작해(가중치만, optimizer 새로 생성) 같은 손실·동적 혼합·학습 시 `rms_norm`으로 최대 200 epoch, 조기 종료 30 epoch로 학습했습니다.
  조기 종료는 발동하지 않았고 best는 179 epoch입니다 (train64 4.010, 차이 0.40으로 8단계 0.48보다 작음).
  validation 화자는 train에 없으므로 남은 차이를 화자 불일치로 보고, 혼합 전 clean 음성에만 다음 증강을 적용했습니다 (목표 = 증강된 clean, SNR도 증강된 clean 기준).
  - 속도 변환 (speed perturbation, Ko et al. 2015): 확률 0.5로 배율 f ~ U(0.9, 1.1) (1/200 단위)로 다상(polyphase) 리샘플링해 템포와 음높이를 함께 바꾼 뒤,
    무작위 위치에서 잘라내거나(f < 1) 0으로 채워(f > 1) 원래 길이 48000 샘플로 맞춥니다. 앨리어싱 방지 Kaiser FIR (저지대역 80 dB)을 씁니다.
  - 무작위 EQ: 확률 0.5로 low-shelf (코너 U(150, 500) Hz) + high-shelf (코너 U(2, 5) kHz) 바이쿼드 (RBJ Audio EQ Cookbook, shelf slope 1),
    이득 각각 U(−6, +6) dB를 적용하고 원래 RMS로 되돌립니다.
  - 8단계 + `rms_norm` 대비: validation +0.0612 (z 11.8), val_remix +0.0562 (z 11.9). validation 화자 5명과 상위 5개 잡음 유형 모두에서 올랐습니다.
    함께 평가한 `gru_v8p2z3a`(속도 변환만)도 통과했으나 validation 3.5828로 낮습니다.
- 10단계 (`gru_v8p2z3d`): `gru_v8p2z3b`에서 시작해(가중치만, optimizer 새로 생성) 같은 손실·동적 혼합·학습 시 `rms_norm`으로 최대 200 epoch, 조기 종료 30 epoch, seed 2로 학습했습니다.
  169 epoch에서 조기 종료했고 best는 139 epoch입니다 (train64 4.007, 차이 0.37로 9단계 0.40보다 작음).
  - clean 쪽 증강을 강화했습니다: 속도 변환 확률 0.7, 배율 U(0.85, 1.15); 무작위 EQ 확률 0.7, 이득 U(−9, +9) dB (코너 주파수는 9단계와 같음).
  - 9단계 + `rms_norm` 대비: validation +0.0296 (z 4.7), val_remix +0.0240 (z 7.2). validation 화자 5명 모두 두 세트에서 올랐습니다.
    함께 평가한 `gru_v8p2z3c`(9단계와 같은 증강으로 이어 학습, seed 1)도 통과했으나 validation 3.6136으로 낮습니다.
- 11단계 (`gru_v8p2z3e`): `gru_v8p2z3d`에서 시작해(가중치만, optimizer 새로 생성) 같은 손실·동적 혼합·학습 시 `rms_norm`으로 최대 200 epoch, 조기 종료 30 epoch, seed 3으로 학습했습니다.
  134 epoch에서 조기 종료했고 best는 104 epoch입니다 (train64 3.986, 차이 0.33으로 10단계 0.37보다 작음).
  - clean 쪽 증강을 더 강화했습니다: 속도 변환 확률 0.8, 배율 U(0.80, 1.20); 무작위 EQ 확률 0.8, 이득 U(−12, +12) dB (코너 주파수는 9단계와 같음).
  - 10단계 + `rms_norm` 대비: validation +0.0174 (z 5.2), val_remix +0.0093 (z 3.1). 상위 5개 잡음 유형은 두 세트 모두에서 올랐고,
    화자별로는 speaker015의 val_remix(−0.009, 1 SE 이내)만 음수입니다.
  - 함께 평가한 `gru_v8p2z4w`(10단계 가중치를 BiGRU hidden 384로 넓혀 이어 학습)도 통과했으나 validation 3.6455로 낮아 제출하지 않았습니다 (`exp/r2-dmix`에만 있음).
- 학습 재현 (`exp/r2-dpesq` 브랜치): `pip install --no-deps -r requirements-dpesq.txt` (torch-pesq 0.1.2, torchtyping 0.1.5, typeguard 2.13.3; 학습 전용,
  `requirements.txt`에는 없음) 후 `python scripts/train_dpesq.py --config configs/dl/gru_v8p2.yaml --data-root <데이터 폴더>`,
  `cp outputs/ckpt/gru_v8p2/best.pt weights/gru_v8p2.pt`. 6단계는 이어서 `--config configs/dl/gru_v8p2x.yaml`, `cp outputs/ckpt/gru_v8p2x/best.pt weights/gru_v8p2x.pt`, 7단계는 `--config configs/dl/gru_v8p2y.yaml`, `cp outputs/ckpt/gru_v8p2y/best.pt weights/gru_v8p2y.pt`입니다.
  8단계는 `exp/r2-dmix` 브랜치에서 `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z2.yaml --data-root <데이터 폴더>`, `cp outputs/ckpt/gru_v8p2z2/best.pt weights/gru_v8p2z2.pt`입니다.
  9단계는 같은 브랜치에서 `--config configs/dl/gru_v8p2z3b.yaml`, `cp outputs/ckpt/gru_v8p2z3b/best.pt weights/gru_v8p2z3b.pt`, 10단계는 `--config configs/dl/gru_v8p2z3d.yaml`, `cp outputs/ckpt/gru_v8p2z3d/best.pt weights/gru_v8p2z3d.pt`,
  11단계는 `--config configs/dl/gru_v8p2z3e.yaml`, `cp outputs/ckpt/gru_v8p2z3e/best.pt weights/gru_v8p2z3e.pt`입니다.
  12단계는 `exp/r2-ext` 브랜치에서 `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z6a.yaml --data-root <데이터 폴더> --ext-package <외부 데이터 패키지>`
  (패키지는 `scripts/gen/build_ext_package.py`로 생성, `docs/external_data.md`), `cp outputs/ckpt/gru_v8p2z6a/best.pt weights/gru_v8p2z6a.pt`입니다. 13단계는 3절의 `scripts/wise_ft.py` 명령입니다.
  14단계는 `exp/r2-ext` 브랜치에서 `python scripts/widen_gru.py --src weights/gru_v8p2zw80.pt --hidden 384 --seed 10 --out weights/gru_v8p2zw80_w384.pt` 후
  `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z7w.yaml --data-root <데이터 폴더> --ext-package <외부 데이터 패키지>`, `cp outputs/ckpt/gru_v8p2z7w/best.pt weights/gru_v8p2z7w.pt`입니다.
  15단계는 같은 브랜치에서 `python scripts/widen_gru.py --src weights/gru_v8p2z7w.pt --hidden 512 --seed 11 --out weights/gru_v8p2z7w_w512.pt --label gru_v8p2z7w_w512` 후
  `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z8w.yaml --data-root <데이터 폴더> --ext-package <외부 데이터 패키지>`, `cp outputs/ckpt/gru_v8p2z8w/best.pt weights/gru_v8p2z8w.pt`입니다.
  16단계는 같은 브랜치에서 `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z9b.yaml --data-root <데이터 폴더> --ext-package <외부 데이터 패키지>`
  (설정의 `init_from: weights/gru_v8p2z8w.pt`에서 새 출력층만 0으로 두고 나머지를 읽음), `cp outputs/ckpt/gru_v8p2z9b/best.pt weights/gru_v8p2z9b.pt`입니다.
  17단계는 같은 브랜치에서 `python scripts/gen/build_ext_package.py --name nrc_ext_z10 --corpora all --dev-sets gen_unseen_dev gen_multi_dev gen_unseen2_dev --libri-from data_ext/pkg/nrc_ext_z6`로 패키지를 만든 뒤
  `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z10a.yaml --data-root <데이터 폴더> --ext-package <nrc_ext_z10 패키지>`, `cp outputs/ckpt/gru_v8p2z10a/best.pt weights/gru_v8p2z10a.pt`입니다.
  18단계는 `exp/r2-aug` 브랜치에서 `python scripts/train_dpesq.py --config configs/dl/gru_v8p2z11a.yaml --data-root <데이터 폴더> --ext-package <nrc_ext_z10 패키지>`
  (설정의 `init_from: weights/gru_v8p2z10a.pt`), `cp outputs/ckpt/gru_v8p2z11a/best.pt weights/gru_v8p2z11a.pt`입니다.
- 12단계 (`gru_v8p2z6a`): `gru_v8p2z3e`에서 시작해(가중치만, optimizer 새로 생성) 같은 손실·학습 시 `rms_norm`·11단계 clean 증강으로 300 epoch × 81 step, seed 7로 학습했습니다.
  동적 혼합 대신 외부 혼합을 씁니다: clean은 확률 0.5로 LibriSpeech 부분 집합(3 s 무작위 구간), 잡음은 확률 0.6으로 외부 train_pool(코퍼스 균등), SNR U(−10, 20) dB, 확률 0.3으로 두 번째 잡음(첫 잡음 대비 U(−10, 0) dB).
  2 epoch마다 validation, gen_unseen_dev, gen_multi_dev 평균 PESQ(선택 지표)로 best를 골랐습니다 (조기 종료 20회, 발동하지 않음, best = 298 epoch). weight EMA 0.999로 학습한 `gru_v8p2z6b`는 차이가 없어 쓰지 않았습니다.
- 13단계 (`gru_v8p2zw80`): 학습 없이 11·12단계 가중치를 α = 0.8로 혼합했습니다 (WiSE-FT, Wortsman et al. 2022). 모든 실수 텐서(파라미터와 feat_mean/feat_std 등 정규화 버퍼)에 같은 α를 씁니다.
  α 0.2–0.8 (0.1 간격)을 validation, gen_unseen_dev, gen_multi_dev로만 평가해 1절의 규칙으로 골랐습니다. validation 손실은 α ≤ 0.5에서 0 이상이고 그 뒤로 늘어나며,
  일반화 dev 이득은 α에 거의 비례하므로 α = 0.8에서 `gru_v8p2z6a` dev 이득의 95 %를 validation 손실의 40 %로 얻습니다 (`docs/exp_r2_ext.md`, `exp/r2-ext`).
- 14단계 (`gru_v8p2z7w`): 13단계 가중치의 BiGRU를 hidden 384로 넓힌 뒤(3절; 20개 validation 파일에서 넓히기 전과 출력 차이 최대 2.8e-7) 12단계와 같은 외부 혼합·손실·학습 시 `rms_norm`·clean 증강·선택 지표로
  최대 300 epoch × 81 step, 조기 종료 20회(40 epoch), seed 10, EMA 없음으로 학습했습니다. 188 epoch에서 조기 종료했고 best는 148 epoch입니다
  (선택 지표 3.0993, 13단계 3.0726 대비 +0.027; train64 3.928, 차이 0.31).
  - 같은 조건에서 크기를 그대로 둔 대조군 `gru_v8p2z7`(hidden 256, seed 9)은 24 epoch에서 멈춰(선택 지표 +0.002, 64 epoch 조기 종료) 일반화 테스트에서 오르지 않았습니다.
    따라서 이득은 학습 시간이 아니라 늘어난 모델 크기에서 왔습니다.
  - Colab T4에서 epoch당 약 30 s + 2 epoch마다 평가 약 67 s.
- 15단계 (`gru_v8p2z8w`): 14단계 가중치의 BiGRU를 hidden 512로 넓힌 뒤(20개 validation 파일에서 넓히기 전과 출력 차이 최대 2.46e-7) 14단계와 같은 외부 혼합·손실·학습 시 `rms_norm`·clean 증강·선택 지표로
  최대 300 epoch × 81 step, 조기 종료 20회(40 epoch), seed 11, EMA 없음으로 학습했습니다. 112 epoch에서 조기 종료했고 best는 72 epoch입니다
  (선택 지표 3.1202, 14단계 3.0993 대비 +0.021; validation 3.6309, gen_unseen_dev 3.0929, gen_multi_dev 2.6368; train64 3.906, 차이 0.27).
  - 같은 시작 가중치 크기(hidden 384)에서 챌린지 잡음 비율 0.6, SNR U(−15, 15) dB로 학습한 `gru_v8p2z8c`(seed 12)는 선택 지표가 14단계보다 오르지 않아(best 6 epoch, 3.0970) 일반화 테스트에서 내려갔습니다.
- 16단계 (`gru_v8p2z9b`): 15단계 가중치에 위상 회전·크기 보정 출력층(각각 Linear(1024 → 257), 가중치·편향 0)을 더해(3절; 20개 validation 파일에서 15단계와 출력 차이 0) 15단계와 같은 외부 혼합·손실·학습 시 `rms_norm`·clean 증강·선택 지표로
  최대 300 epoch × 81 step, 조기 종료 20회(40 epoch), seed 14, EMA 없음, Adam 새로 생성으로 학습했습니다. 146 epoch에서 조기 종료했고 best는 106 epoch입니다
  (선택 지표 3.1688, 15단계 3.1202 대비 +0.049; validation 3.6819, gen_unseen_dev 3.1337, gen_multi_dev 2.6907; train64 3.904, 차이 0.22로 15단계 0.27보다 작음).
  - cmag 손실은 복소 출력과 맞도록 m · g · \|X\|에 적용하고, 위상 φ는 파형에서 계산하는 PESQ 손실을 통해서만 학습됩니다.
  - 마스크 사용량 (`exp/r2-ext`의 `scripts/gen/r2_z9_mask_stats.py`, validation 전체 STFT bin): 평균 \|φ\| 40.0°, \|φ\| > 10°인 bin 83.9 % (음성 우세 bin m > 0.5에서도 75.7 %);
    g · m > 1인 bin은 0.67 %(평균 1.18배)로 드물어, 크기 보정은 주로 m과 함께 크기를 세밀하게 줄이는 데 쓰입니다.
  - 함께 학습한 `gru_v8p2z9a`(위상 출력층만, seed 13)는 best 40 epoch, 선택 지표 3.1424로 모든 세트에서 `gru_v8p2z9b`보다 낮았습니다.
  - Colab T4에서 epoch당 약 35 s + 2 epoch마다 평가.
- 17단계 (`gru_v8p2z10a`): 16단계 가중치에서 시작해(모든 키 일치, Adam 새로 생성) 16단계와 같은 손실·학습 시 `rms_norm`·clean 증강으로, 잡음 풀만 6개 코퍼스(`nrc_ext_z10`: DEMAND, ESC-50, MUSAN, WHAM!, UrbanSound8K, FSD50K)로 넓혀
  최대 300 epoch × 81 step, 조기 종료 20회(40 epoch), seed 15, EMA 없음으로 학습했습니다. 외부 잡음 비율 0.6 (코퍼스당 0.1), 선택 지표 = validation, gen_unseen_dev, gen_multi_dev, gen_unseen2_dev 평균 PESQ.
  242 epoch에서 조기 종료했고 best는 202 epoch입니다 (선택 지표 3.1233, 16단계 3.0853 대비 +0.038; validation 3.6920, gen_unseen_dev 3.1761, gen_multi_dev 2.7403, gen_unseen2_dev 2.8850; train64 3.930, 차이 0.24).
  - 외부 잡음 비율 0.8 (seed 16)로 학습한 `gru_v8p2z10b`는 best 116 epoch, 선택 지표 3.1127로 낮았습니다 (validation 3.6773).
  - Colab T4에서 epoch당 약 37 s + 2 epoch마다 평가.
- 18단계 (`gru_v8p2z11a`): 17단계 가중치에서 시작해(모든 키 일치, Adam 새로 생성) 17단계와 같은 손실·외부 혼합·학습 시 `rms_norm`·clean 증강·선택 지표로
  최대 300 epoch × 81 step, 조기 종료 20회(40 epoch), seed 17, EMA 없음으로 학습했습니다. 102 epoch에서 조기 종료했고 best는 62 epoch입니다
  (선택 지표 3.1359, 17단계 3.1233 대비 +0.013; validation 3.6893, gen_unseen_dev 3.1925, gen_multi_dev 2.7615, gen_unseen2_dev 2.9004; train64 3.908, 차이 0.22).
  - 잡음 쪽 증강 두 가지 (팀원 브랜치 `CJY-noise-reduction`의 아이디어를 우리 코드 `src/nrc/data/synth.py`로 구현, `exp/r2-aug`; 끄면 이전 로더와 같은 배치):
    합성 잡음 — 확률 0.15로 잡음 원천을 유색 잡음(white/pink/brown), 험(기본음 + 배음), 비프·스윕, 사이렌, 클릭 중 하나로 생성합니다.
    잡음 스펙트럼 모양 무작위화 — 확률 0.5로 바블이 아닌 잡음에 3–6개 대역의 부드러운 무작위 EQ (±12 dB 이내)를 적용합니다.
  - 함께 학습한 `gru_v8p2z11b`(합성 바블, seed 18)는 best 6 epoch, 선택 지표 3.1060으로 17단계보다 낮아 테스트 평가 없이 종료했습니다.
  - Colab T4에서 epoch당 약 41 s + 2 epoch마다 평가.

학습 재현 (`dl-main` 브랜치, 단계 순서대로, 각 단계 best 가중치를 `weights/<이름>.pt`로 복사):

```bash
git checkout dl-main
conda env create -f environment.yml && conda activate nrc   # Colab: pip install pesq==0.0.4 pystoi soundfile pyyaml
python scripts/train.py --config configs/dl/gru_v2b.yaml --data-root <데이터 폴더>
cp outputs/ckpt/gru_v2b/best.pt weights/gru_v2b.pt     # 이어서 gru_v3b, gru_v4b, gru_v5b
```

Colab 노트북 실행 순서 (`notebooks/colab_train.ipynb`): 런타임을 T4 GPU로 변경 → 셀 1 (Drive 마운트) → 셀 2 (저장소 clone, 시작 가중치 확인) →
셀 3 (pip 설치) → 셀 4 (데이터 복사) → 셀 5 (학습, 끊기면 다시 실행하면 `last.pt`에서 이어서 학습) → 셀 6 (best epoch / val PESQ 출력).
5–11단계는 `exp/r2-dpesq` (8–11단계는 `exp/r2-dmix`) 브랜치의 같은 노트북을 같은 순서로 실행합니다 (셀 3에서 torch-pesq 설치·동작 확인, 셀 5의 `CONFIGS`에서 학습할 설정 선택, 셀 6 학습, 셀 7 best epoch / val PESQ 출력).

### 5. 추론 명령

```bash
python main.py                                   # input/ -> output/
python main.py --input <noisy dir> --output <out dir>
python main.py --z11a-only                       # 예비: gru_v8p2z11a 단독 (configs/submission_z11a.yaml)
python main.py --timing                          # 파일당·모델별 처리 시간 출력
```

- `input/`의 WAV 파일을 처리해 `output/` 바로 아래에 **같은 파일명**으로 저장합니다 (16 kHz 모노 16-bit PCM 입력 → 16 kHz 모노 16-bit PCM, 샘플 수 동일).
  `output/`에는 입력 WAV와 같은 이름의 파일만 생기며 로그 등 다른 파일은 쓰지 않습니다 (진행 정보는 화면에만 출력).
- 16 kHz가 아닌 입력·다채널 입력도 처리하며 입력과 같은 샘플링 주파수, 채널 수, 샘플 수, WAV 서브타입으로 저장합니다. 처리에 실패한 파일은 원본을 복사합니다.
- **P2-ens 처리 시간** (2026-12-13, `python main.py --timing`, 개발 환경 `torch 2.14.1+cpu`, validation 164개, `logs/r2_promote/main_val_p2ens.log`):
  모델 불러오기 4.1 s, 파일당 **10.3 s** (MP-SENet 4.5 s, ZipEnhancer 4.1 s, `gru_v8p2z11a` 0.25 s, 후처리 5개 1.5 s), 164개 1,697 s. 483개 추정 10.3 s × 483 ≈ 5,000 s ≈ **1.4시간**.
  같은 날 같은 20개 파일 교대 측정 (`logs/r2_gate3/time_main.txt`, `time_post.txt`): P2 9.8 s → P2-ens 12.5 s/파일, 후처리 단계만 0.33 → 1.60 s (+1.3 s).
  같은 PC가 느렸던 2026-12-09 측정(P2 27.9 s/파일)에 후처리 추가분을 더하면 P2-ens는 파일당 약 29–31 s, 483개 약 **4시간**입니다.
  새 clone + 새 pip venv `torch 2.15.0+cpu` (e2e, 2026-12-13, `logs/r2_promote/e2e_p2ens.log`): 모델 불러오기 3.2 s, 파일당 **9.4 s** (MP-SENet 3.9 s, ZipEnhancer 4.0 s, `gru_v8p2z11a` 0.11 s, 후처리 5개 1.46 s),
  164개 1,548 s; 483개 추정 9.4 s × 483 ≈ 4,560 s ≈ **1.3시간**.
  시간이 부족하면 `python main.py --z11a-only` (483개 약 2분)를 씁니다.
- **P2 처리 시간** (2026-12-09, `python main.py --timing`, 새 clone + 새 pip venv `torch 2.15.0+cpu`, validation 164개, `logs/r2_promote/e2e_p2.log`):
  모델 불러오기 10.6 s, 파일당 **27.9 s** (MP-SENet 16.9 s, ZipEnhancer 9.9 s, `gru_v8p2z11a` 0.35 s, 후처리 0.8 s), 164개 4,580 s.
  483개 추정 27.9 s × 483 ≈ 13,500 s ≈ **3.7시간**. 측정 PC: Intel Core i5-1240P 노트북 (Windows 11, AC 전원, 최고 성능 전원 모드, `torch.set_num_threads(4)`);
  부하 중 클럭이 약 1.36–1.43 GHz (기본 1.7 GHz의 약 80 %, 열·전력 제한)로 내려가 있었으므로 더 빠른 CPU에서는 짧아집니다.
  이전 모델 기준이던 '483개 1.5시간 이내' 목표는 P2에서 이 측정값으로 대신합니다. 시간이 부족하면 `python main.py --z11a-only` (483개 약 2분)를 씁니다.
  같은 세션의 개발 환경(`torch 2.14.1`) 20개: 27.2 s/파일 (MP-SENet 14.0 s, ZipEnhancer 11.5 s).
- (이전 모델) 처리 시간 (2026-11-25, Windows 11 노트북, AC 전원, 다른 앱 종료): validation 164개 파일 CPU **33.2 s** (개발 환경 5회 중앙값, 범위 25.5–44.9 s,
  `logs/cpu_time_r2_v8p2z3e.log`, 측정 모델 `gru_v8p2z3e`), 새 pip venv (`torch 2.15.0+cpu`) 24.6 s; val_remix 328개 59.4 s. `gru_v8p2zw80`은 구조·파라미터 수가 같아 연산량이 같습니다. `gru_v8p2z7w` (hidden 384): validation 164개 30.6 s (2026-11-30, 개발 환경 3회 중앙값, 범위 28.2–31.0 s, `logs/cpu_time_r2_v8p2z7w.log`). 제출 모델 `gru_v8p2z8w` (hidden 512): validation 164개 **35.1 s** (2026-11-30, 같은 세션에서 `gru_v8p2z7w`와 번갈아 측정, 부하가 없던 2회 34.1 / 35.1 s, 같은 2회의 `gru_v8p2z7w` 28.4 / 27.7 s; 483개 약 1.8분, `logs/cpu_time_r2_v8p2z8w.log`). 제출 모델 `gru_v8p2z9b`: 같은 세션에서 `gru_v8p2z8w`와 번갈아 측정해 약 5 % 느렸습니다 (2026-12-01, 노트북 배터리 전원이라 전체가 약 3배 느린 세션: `gru_v8p2z9b` 99.0 / 103.9 s, `gru_v8p2z8w` 96.9 / 96.0 s; `logs/cpu_time_r2_v8p2z9b.log`). AC 전원 기준으로 환산하면 validation 164개 약 37 s, 483개 약 2분입니다. 제출 모델 `gru_v8p2z10a`는 `gru_v8p2z9b`와 구조·파라미터 수가 같아 연산량이 같습니다 (2026-12-02, 같은 세션에서 번갈아 측정한 2·3회 평균: `gru_v8p2z10a` 96.5 s, `gru_v8p2z9b` 100.8 s; 다른 부하로 66–117 s 범위; `logs/cpu_time_r2_v8p2z10.log`). 제출 모델 `gru_v8p2z11a`도 구조·파라미터 수·추론 경로가 같아 연산량이 같습니다 (2026-12-03, 같은 세션에서 번갈아 측정한 2·3회 평균: `gru_v8p2z11a` 151.9 s, `gru_v8p2z10a` 159.5 s; 노트북 배터리 전원이라 AC 전원보다 약 3배 느린 세션; `logs/cpu_time_r2_v8p2z11a.log`).

### 6. 선택 가중치의 validation 점수

**제출 모델 P2-ens** — `main.py` 출력 (개발 환경 `torch 2.14.1+cpu`, 코드 커밋 f4cb471, `scripts/eval.py --pred-dir`, `logs/r2_promote/eval_main_val_p2ens.log`).
나머지 세트는 승격 평가(`exp/r2-gate3`, `logs/r2_gate3/gate.txt`, 같은 16-bit 경로)의 값입니다. 차이는 P2 대비 대응 차이 (z).

| 세트 | n | PESQ P2 | PESQ P2-ens | ΔPESQ (z) | SNR P2 (dB) | SNR P2-ens (dB) |
|---|---|---|---|---|---|---|
| validation (`main.py`) | 164 | 3.8430 | **3.8575** | – | −0.02 | **−0.02** |
| validation (승격 평가) | 164 | 3.8437 | 3.8584 | +0.0147 (5.5) | −0.02 | −0.02 |
| val_remix | 328 | 3.7154 | 3.7334 | +0.0179 (4.2) | +0.00 | +0.01 |
| G_unseen3_test | 328 | 3.1436 | 3.1670 | +0.0234 (5.7) | +0.10 | +0.10 |
| G_unseen_test | 328 | 3.6026 | 3.6277 | +0.0251 (8.8) | −0.01 | +0.00 |
| G_unseen2_test | 328 | 3.2691 | 3.3024 | +0.0333 (9.9) | +0.10 | +0.09 |
| G_multi_test | 164 | 3.2950 | 3.3253 | +0.0303 (7.4) | +0.10 | +0.10 |
| G_low | 328 | 2.5946 | 2.6156 | +0.0210 (2.7) | +0.06 | +0.06 |

| validation (P2-ens, `main.py`) | 0 dB (15) | 5 dB (38) | 10 dB (55) | 15 dB (56) | easy (99) | moderate (41) | hard (24) |
|---|---|---|---|---|---|---|---|
| PESQ | 3.3603 | 3.6810 | 3.9195 | 4.0495 | 3.7793 | 3.9299 | 4.0563 |
| SNR (dB) | +0.05 | +0.03 | −0.07 | −0.01 | −0.00 | +0.02 | −0.14 |

승격 평가의 validation 3.8584와 `main.py` 출력 3.8575의 차이 −0.0009는 P2와 같은 원인(16-bit 쓰기 방식과 사전학습 모델 실행 경로, 모든 파일 1 LSB 이내)입니다.

**P2 (sub-20261209)** — `main.py` 출력 (새 clone + 새 pip venv `torch 2.15.0+cpu`, 코드 커밋 79073bd, `scripts/eval.py --pred-dir`, `logs/r2_promote/e2e_p2.log`).
val_remix와 일반화 세트는 승격 평가(`exp/r2-post`, `docs/exp_r2_post.md`)의 값입니다. 차이는 `gru_v8p2z11a` + rms_norm 대비 대응 차이 ± SE (z).

| 세트 | n | PESQ gru_v8p2z11a | PESQ P2 | ΔPESQ (z) | SNR gru_v8p2z11a (dB) | SNR P2 (dB) |
|---|---|---|---|---|---|---|
| validation (`main.py`) | 164 | 3.6893 | **3.8430** | +0.154 ± 0.011 (14.1) | −0.15 | **−0.02** |
| val_remix | 328 | 3.5459 | 3.7154 | +0.170 ± 0.009 (18.6) | −0.11 | +0.00 |
| G_unseen3_test | 328 | 2.8637 | 3.1436 | +0.280 ± 0.011 (26.2) | +0.06 | +0.10 |
| G_low | 328 | 2.3348 | 2.5946 | +0.260 ± 0.013 (20.9) | +0.02 | +0.06 |

| validation (P2, `main.py`) | 0 dB (15) | 5 dB (38) | 10 dB (55) | 15 dB (56) | easy (99) | moderate (41) | hard (24) |
|---|---|---|---|---|---|---|---|
| PESQ | 3.3343 | 3.6613 | 3.9071 | 4.0398 | 3.7643 | 3.9057 | 4.0608 |
| SNR (dB) | +0.05 | +0.03 | −0.08 | −0.02 | −0.01 | +0.02 | −0.16 |

승격 평가 때의 validation 3.8437 (캐시된 16-bit 모델 출력)과 `main.py` 출력 3.8430의 차이 −0.0007은 16-bit 반올림과 `torch` 버전 차이(1 LSB)에서 옵니다.

**직전 후보 `gru_v8p2z11a` + rms_norm (P2의 첫 단계, 예비 `--z11a-only`)**

`main.py` 출력 (16-bit WAV), PESQ-WB `pesq==0.0.4` 16 kHz, SNR = 과목 정의. 코드 커밋 6f4d76e (`scripts/e2e_check.py`, `torch 2.15.0` 새 venv 출력도 바이트 단위로 동일; `exp/r2-aug`의 `scripts/eval.py` 16-bit 결과 b11e334와 파일별로 같음).
val_remix = validation 쌍만으로 만든 보조 검증 세트 (잡음 재조합, 328개, `scripts/make_val_remix.py`); 체크포인트·α 선택에는 쓰지 않았습니다.
**SNR은 PESQ와 의도적으로 교환했습니다** (4절): 목표가 PESQ-WB이므로 SNR이 입력보다 낮아도 PESQ가 가장 높은 가중치를 골랐습니다.
`rms_norm`은 출력을 입력 레벨로 되돌리지 않으므로 SNR이 더 낮아집니다.

| 세트 | n | PESQ noisy | PESQ gru_v5b (예비) | PESQ gru_v8p2z3e + rms_norm | PESQ gru_v8p2zw80 + rms_norm | PESQ gru_v8p2z7w + rms_norm | PESQ gru_v8p2z8w + rms_norm | PESQ gru_v8p2z9b + rms_norm | PESQ gru_v8p2z10a + rms_norm (예비) | PESQ gru_v8p2z11a + rms_norm | ΔPESQ (vs noisy) | SNR noisy (dB) | SNR gru_v8p2z10a + rms_norm (dB) | SNR gru_v8p2z11a + rms_norm (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | 164 | 1.3947 | 2.6962 | 3.6534 | 3.6393 | 3.6202 | 3.6309 | 3.6819 | 3.6920 | **3.6893** | +2.2946 | 9.63 | −0.01 | **−0.15** |
| val_remix | 328 | 1.3620 | 2.5170 | 3.4961 | 3.4907 | 3.4820 | 3.4902 | 3.5346 | 3.5492 | 3.5459 | +2.1840 | 7.50 | −0.02 | −0.11 |

**목표 SNR별 (validation)**

| 목표 SNR | n | PESQ noisy | PESQ gru_v8p2z11a + rms_norm | ΔPESQ | (gru_v8p2z10a) | SNR noisy (dB) | SNR gru_v8p2z11a + rms_norm (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|---|
| 0 dB | 15 | 1.0796 | 3.0541 | +1.9745 | 3.0520 | 0.00 | −0.01 | −0.01 |
| 5 dB | 38 | 1.2181 | 3.4944 | +2.2763 | 3.5059 | 5.00 | −0.05 | −5.05 |
| 10 dB | 55 | 1.3575 | 3.7666 | +2.4091 | 3.7639 | 10.00 | −0.23 | −10.23 |
| 15 dB | 56 | 1.6354 | 3.9157 | +2.2804 | 3.9192 | 15.00 | −0.17 | −15.17 |

**잡음 난이도별 (validation)**

| 난이도 | n | PESQ noisy | PESQ gru_v8p2z11a + rms_norm | ΔPESQ | (gru_v8p2z10a) | SNR noisy (dB) | SNR gru_v8p2z11a + rms_norm (dB) | ΔSNR (dB) |
|---|---|---|---|---|---|---|---|---|
| easy | 99 | 1.3112 | 3.6167 | +2.3055 | 3.6144 | 8.23 | −0.12 | −8.36 |
| moderate | 41 | 1.5161 | 3.7591 | +2.2429 | 3.7732 | 10.85 | −0.08 | −10.93 |
| hard | 24 | 1.5317 | 3.8696 | +2.3379 | 3.8734 | 13.33 | −0.38 | −13.71 |

입력 레벨 견고성 (validation, 입력 이득 −30/−20/−10/0 dB):
- gru_v8p2z11a + rms_norm: 3.689/3.689/3.689/3.689
- gru_v8p2z10a + rms_norm: 3.692/3.692/3.692/3.692
- gru_v8p2z10b + rms_norm: 3.677/3.677/3.677/3.677
- gru_v8p2z9b + rms_norm: 3.682/3.682/3.682/3.682
- gru_v8p2z8w + rms_norm: 3.631/3.631/3.631/3.631
- gru_v8p2z7w + rms_norm: 3.620/3.620/3.620/3.620
- gru_v8p2zw80 + rms_norm: 3.639/3.639/3.639/3.639
- gru_v8p2z6a + rms_norm: 3.618/3.618/3.618/3.618
- gru_v8p2z3e + rms_norm: 3.653/3.653/3.653/3.653
- gru_v8p2z3d + rms_norm: 3.636/3.636/3.636/3.636
- gru_v8p2y, 레벨 정규화 끔: 2.607/3.181/3.449/3.508
- gru_v5b: 2.614/2.670/2.684/2.696

선택 규칙 (2차 승격 규칙, CLAUDE.md, 2026-12-02 변경; 들여온 아이디어라 주 조건 z 기준을 2.5로 높임, z11 결과를 보기 전에 정함): 직전 후보 `gru_v8p2z10a` + rms_norm 대비 대응 차이로 다음을 모두 만족해야 합니다.
- 주 조건: 처음 보는 잡음 평가 세트 3개(G_unseen_test + G_unseen2_test + G_multi_test, 820개) 합산 차이 > 0, z ≥ 2.5 → +0.0177 ± 0.0037, z 4.8
- validation 차이 ≥ −0.03 → −0.0027; val_remix 차이 ≥ −0.02 → −0.0033; G_low 차이 ≥ −0.03 → −0.0097; 입력 레벨 견고성 평탄 → 네 레벨 모두 3.689; 전체 e2e PASS
- 누적 하한 (`gru_v8p2z3e` 기준): validation ≥ 3.60 → 3.6893; val_remix ≥ 3.46 → 3.5459
- 함께 학습한 `gru_v8p2z11b`(합성 바블)는 dev 선택 지표가 `gru_v8p2z10a`보다 낮아 테스트 평가 없이 종료했습니다. 혼합(WiSE-FT)은 필요하지 않았습니다.
- 직전 승격 (`gru_v8p2z10a`, `gru_v8p2z9b` 대비): 합산 +0.0459 (z 11.3), validation +0.0101, val_remix +0.0146, G_low +0.0360; 함께 평가한 `gru_v8p2z10b`(외부 잡음 비율 0.8)도 통과했으나 합산 평균이 낮았습니다 (3.0774 vs 3.0823).
- 그 전 승격 (`gru_v8p2z9b`, `gru_v8p2z8w` 대비, 이전 규칙: G_unseen_test + G_multi_test + G_low 합산): 합산 +0.0292 (z 5.2), validation +0.0511, val_remix +0.0444; 함께 평가한 `gru_v8p2z9a`는 모든 조건을 통과했으나 모든 세트에서 낮았습니다.
- 그 전 승격 (`gru_v8p2z8w`, `gru_v8p2z7w` 대비): 합산 +0.0100 (z 3.1), validation +0.0107, val_remix +0.0082; 함께 평가한 `gru_v8p2z8c`는 주 조건(−0.0110, z −3.0)을 넘지 못했습니다.
- 그 전 승격 (`gru_v8p2z7w`, `gru_v8p2zw80` 대비): 합산 +0.0214 (z 5.4), validation −0.0191, val_remix −0.0087; 함께 평가한 `gru_v8p2z7`(hidden 256)은 주 조건(−0.0007)을 넘지 못했습니다.
- 그 전 승격 (`gru_v8p2zw80`, `gru_v8p2z3e` 대비): 합산 +0.2334 (z 16.9), validation −0.0141, val_remix −0.0054; 함께 평가한 `gru_v8p2z6a`(α = 1)는 validation −0.035, val_remix −0.027로 보조 조건을 넘지 못했습니다.

### 7. 절대 경로 수정 위치

- 추론 (`main.py`): 절대 경로를 쓰지 않습니다. 입출력 폴더는 `--input` / `--output` (기본값 `input/`, `output/`, 작업 폴더 기준)으로 바꾸고,
  가중치 경로는 `configs/submission.yaml`의 `params.weights`, `post_weights`, `mpsenet_weights`, `zip_weights` (저장소 폴더 기준 상대 경로)에서 바꿉니다.
- 학습 (`dl-main`): 데이터 폴더는 `scripts/train.py --data-root` 또는 환경 변수 `NRC_DATA_ROOT` (기본값 `data/noise_reduction_challenge`),
  체크포인트 폴더는 `--ckpt-dir` (기본값 `outputs/ckpt/<설정 이름>`).
  Colab 노트북의 절대 경로는 셀 2 (`/content/repo`), 셀 4 (`/content/drive/MyDrive/noise_reduction_challenge`, `/content/data`),
  셀 5 (`CKPT_ROOT = /content/drive/MyDrive/nrc_ckpt`, `--data-root`)에서 바꿉니다.

## 저장소 구조

- `main.py` — 제출용 실행 파일 (`input/` → `output/`)
- `src/nrc/` — 신호 처리 구현 (STFT, 입출력, 지표, `methods/mmse_lsa.py` 등)
- `configs/` — 방법별 설정 파일 (`main`: `submission.yaml` = `dsp_k.yaml`; `r2-prep`: `submission.yaml` = `dl/gru_v8p2z11a.yaml`, 예비 `dl/gru_v8p2z10a.yaml`, `dl/gru_v8p2z9b.yaml`, `dl/gru_v8p2z8w.yaml`, `dl/gru_v8p2z7w.yaml`, `dl/gru_v8p2zw80.yaml`, `dl/gru_v8p2z3e.yaml`, `dl/gru_v8p2z6a.yaml`, `dl/gru_v8p2z3d.yaml`, `dl/gru_v8p2z3b.yaml`, `dl/gru_v8p2z2.yaml`, `dl/gru_v8p2y_rmsn.yaml`, `dl/gru_v5b_off.yaml`), `configs/sweeps/` 그리드 탐색 설정
- `weights/` — 2차 챌린지 학습 가중치 (`r2-prep`: 제출 `gru_v8p2z11a.pt`, 예비 `gru_v8p2z10a.pt`, `gru_v8p2z9b.pt`, `gru_v8p2z8w.pt`, `gru_v8p2z7w.pt`, `gru_v8p2zw80.pt`, `gru_v8p2z3e.pt`, 혼합 원본 `gru_v8p2z6a.pt`, 그 외 `gru_v8p2z3d.pt`, `gru_v8p2z3b.pt`, `gru_v8p2z2.pt`, `gru_v8p2y.pt`, `gru_v5b.pt`, 그 외 `gru_v8p2x.pt`, `gru_v8p2.pt`)
- `scripts/` — 평가 (`eval.py`), 가중치 혼합 (`wise_ft.py`), 그리드 탐색 (`sweep.py`), 점검 (`selfcheck.py`, `e2e_check.py`), 보고서·그림 생성
- `docs/` — validation 결과, 제출 기록, 실험 문서, 참고 문헌, AI 활용 기록, 그림
- `results/` — 실험 결과 기록 (`experiments.csv`)
- `input/`, `output/` — `main.py`의 기본 입력·출력 폴더
- `requirements.txt`, `requirements-dev.txt`, `environment.yml` — 실행용 / 개발용 의존성, conda 환경

개발자용 점검·평가 명령:

```bash
pip install -r requirements-dev.txt
python scripts/selfcheck.py
python scripts/e2e_check.py      # 공지 체크리스트 8항목 PASS/FAIL (새 clone, 새 pip venv 설치, README 명령, 가중치·LFS, 절대 경로, output/ 구성, 16 kHz 모노 48000 샘플, PESQ 계산 가능) + 방법 allow-list; --ref <태그>로 태그 clone 점검
python scripts/eval.py --config configs/submission.yaml --split validation
python scripts/report_val.py     # -> docs/validation_results.md
```

챌린지 데이터는 저장소에 포함되어 있지 않습니다 (data/noise_reduction_challenge, `--data-root`로 변경 가능).

## 참고

- AI 활용 내역서 초안: [docs/ai_report/round1.md](docs/ai_report/round1.md) (작업별 기록: [docs/ai_usage_log.md](docs/ai_usage_log.md))
- 참고 문헌: [docs/references.md](docs/references.md)
- 딥러닝 실험 (BiGRU 마스크, 태그 best-v3 ... best-v8)은 [`dl-main`](../../tree/dl-main) 브랜치에 있으며 1차 챌린지 제출 대상이 아닙니다. `main`에는 병합하지 않습니다.
