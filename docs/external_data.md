# External data (exp/r2-gen generalisation suite; exp/r2-ext z6 training)

Under `data_ext/` (git-ignored), with the inventory in data_ext/inventory.json. main.py never reads these files and
no submitted model so far (up to gru_v8p2z3e) was trained on them.
DEMAND / ESC-50 / MUSAN were prepared with `python -I scripts/gen/prepare_corpora.py`.

| corpus | URL | licence | archive(s) | SHA-256 (first 16 hex) | kept | files / hours |
|---|---|---|---|---|---|---|
| DEMAND | https://zenodo.org/records/1227121 (`<ENV>_16k.zip`, 17 envs) | CC BY-SA 3.0 | 17 zips, 1,767,129,401 B | per zip in data_ext/inventory.json | ch01.wav per environment | 17 / 1.42 h |
| ESC-50 | https://github.com/karoldvl/ESC-50 (master zip) | CC BY-NC 3.0 | ESC-50-master.zip, 645,695,005 B | 805afc618aff80ef | audio/ resampled 44.1 -> 16 kHz (resample_poly 160/441) + meta csv | 2000 / 2.78 h |
| MUSAN | https://www.openslr.org/17/ (musan.tar.gz) | CC BY 4.0 (per the archive README; verify) | musan.tar.gz, 11,086,114,085 B (deleted after extraction) | 86d1061c7e15b5c9 | musan/noise/ only | 930 / 6.23 h |
| LibriSpeech train-clean-100 (Panayotov et al. 2015) | https://www.openslr.org/resources/12/train-clean-100.tar.gz (fetched from the openslr.elda.org / openslr.trmal.net mirrors, 2026-11-26) | CC BY 4.0 | train-clean-100.tar.gz, 6,387,309,499 B; md5 2a93770f6d5c6c964bc36631d331a522 (= published) | d4ddd1d5a6ab3030 (full in inventory.json) | see the keep rule below | 28,539 utts / 251 speakers / 100.59 h in the archive; kept 7,415 / 223 / 22.59 h |

Overlap exclusions: splits/gen/excluded.txt (96 files) and splits/gen/overlap_matches.csv. Splits: splits/gen/summary.csv.
Pretrained repos (data_ext/repos/): MP-SENet @ 89932cf, CMGAN @ 3994600. DeepFilterNet3 comes from pip deepfilternet 0.5.6.

## Use per split (exp/r2-ext, gru_v8p2z6a / gru_v8p2z6b)
- **Training:**
  - the LibriSpeech subset (clean speech);
  - DEMAND / ESC-50 / MUSAN **train_pool** (`splits/gen/*_train_pool.txt` minus excluded.txt) as noise, via the `ext_mix` option of `nrc.data.remix.RemixData`.
- **Model selection:** gen_unseen_dev and gen_multi_dev (built from the gen_dev noise lists), together with challenge validation.
- **Never used in training or selection:** gen_test noise and the G_unseen_test / G_multi_test / G_low sets. They are kept for the final promotion test only. The loader (`nrc.data.extpool.check_noise_rels`) and the package builder assert that no gen_dev, gen_test or excluded file is in the training noise pool.

### LibriSpeech keep rule (`python -I scripts/gen/prepare_librispeech.py`; log in logs/r2_ext_librispeech.txt)
The tarball is streamed (`tarfile` in `r|gz` mode), so nothing is extracted. FLAC files are decoded to int16; the audio is already 16 kHz.
1. Duration ≥ 3 s (27,952 utterances).
2. WADA-SNR (Kim & Stern 2008; `scripts/gen/wada.py`, Monte-Carlo G table) ≥ 30 dB, computed on the non-zero samples (15,230). Exact int16 zeros, about 1 % of samples, would saturate the estimate. The estimator reads low on our checks: speech plus white noise at a true 10 / 20 / 30 dB comes back as about 6.7 / 13.2 / 18.6 dB. That makes the 30 dB threshold conservative.
3. No Haitsma–Kalker fingerprint match (BER < 0.35) against challenge train + validation clean. There were 0 matches; the lowest BER was 0.408.
4. At most 40 utterances per speaker, chosen by highest WADA-SNR (ties broken by id). 68 speakers have fewer than 40 eligible utterances, and 28 have none.
5. Each utterance is stored as at most a 12 s window, with the start seeded by crc32 of the utterance id.

The result is 7,415 utterances, 22.59 h, 10 int16 shards totalling 2.60 GB. The median WADA-SNR is 53.3 dB for the kept utterances and 31.3 dB for the whole archive.

### Drive package `data_ext/pkg/nrc_ext_z6` (`python -I scripts/gen/build_ext_package.py`; log in logs/r2_ext_package.txt)
- `librispeech/`: the shards above, 2.602 GB.
- `noise_pool/`: train_pool noise after `noiselib.active_noise`, 0.702 GB.
  - 1,987 files: DEMAND 12 (1.00 h), ESC-50 1,355 (1.56 h), MUSAN 620 (3.53 h).
  - Status: 1,431 kept, 556 trimmed, 13 silent and dropped.
- `gen/`: gen_unseen_dev and gen_multi_dev, 0.095 GB.
- `MANIFEST.json`: the SHA-256 of all 1,002 files.

Total 3.399 GB. Upload it to `MyDrive/nrc_ext_z6`; the Colab notebook re-checks every hash.

## z10 corpora (exp/r2-ext, gru_v8p2z10a / gru_v8p2z10b; 2026-12-02)
Prepared with `python -I scripts/gen/prepare_corpora.py --corpus wham_select wham us8k fsd50k`. Output is 16 kHz mono
16-bit (channel 0) under data_ext/<corpus>/, with meta.csv and data_ext/inventory.json. Downloads are logged in
logs/r2_z10/: Zenodo files via parallel range requests (`logs/r2_z10/download_parallel.sh`) with md5 checked against
the Zenodo API, and WHAM! members via HTTP range (`scripts/gen/remote_zip.py`) with each member's CRC-32 checked.

| corpus | URL / version | licence | archive(s) | kept | files / hours | split (unit) → train_pool / gen_dev / gen_test |
|---|---|---|---|---|---|---|
| WHAM! noise (Wichern et al. 2019) | http://wham.whisper.ai, `wham_noise.zip` (S3 ETag 03385b2ed63d5db09252d04fe0889148-2170, 18,194,930,748 B; published md5 d5af1564…, whole archive not downloaded) | CC BY-NC 4.0 per the LibriMix paper (arXiv:2005.11262) and the audeering catalog; not stated on wham.whisper.ai (verify) | only the selected members were read (4.32 GB compressed) | channel 0; per split, clips taken round-robin over the original recordings (File ID) until 14 / 2 / 4 h | 6,860 / 20.0 h | official tr / cv / tt, location-disjoint (25 / 11 / 8 locations, 188 / 37 / 24 recordings) → 4,842 / 684 / 1,334 |
| UrbanSound8K v1.0.0 (Salamon et al. 2014) | https://zenodo.org/records/1203745 | CC BY-NC 4.0 per the Zenodo record (some catalogs list CC BY-NC 3.0; verify) | UrbanSound8K.tar.gz, 6,023,741,708 B, md5 9aa69802… (= Zenodo), SHA-256 bac1d1b642484a41… | all classes except street_music (1,000 clips, music); native rate → 16 kHz resample_poly | 7,732 / 7.64 h | freesound fsID, sha1 mod 100 → 4,874 / 783 / 1,197 |
| FSD50K v1.0, eval set (Fonseca et al. 2022) | https://zenodo.org/records/4060432 | dataset CC BY 4.0; per clip (kept): CC0 3,398, CC BY 3.0 2,127, CC BY-NC 3.0 938, Sampling+ 266 (per file in data_ext/fsd50k/meta.csv) | FSD50K.eval_audio.z01 + .zip (3,221,225,472 + 3,037,675,767 B, md5 = Zenodo; extracted with Bandizip `bz x`), ground_truth.zip, metadata.zip | eval clips with no label in the Human_voice / Speech / Singing / Music / Musical_instrument families (3,502 of 10,231 dropped); 44.1 → 16 kHz resample_poly 160/441 | 6,729 / 19.43 h | freesound uploader, sha1 mod 100 → 4,601 / 489 / 1,209 |

Overlap: `scripts/gen/check_overlap_new.py` (log logs/gen_overlap_new.txt).
- 0 matches with the challenge noise.
- 1,308 new files excluded: US8K 878, FSD50K 430. They are freesound duplicates of ESC-50 / MUSAN or of each other.
  Only the new member of a match is excluded, so the old lists and sets are unchanged.
- Lists: splits/gen/excluded_new.txt, splits/gen/overlap_matches_new.csv.

### Use per split (z10)
- **Training:** the `{wham,us8k,fsd50k}_train_pool.txt` lists, minus the excluded files, form the noise in `nrc_ext_z10`,
  together with the z6 contents (LibriSpeech subset, DEMAND / ESC-50 / MUSAN train_pool).
- **Round-2 submission:** gru_v8p2z10a (promoted 2026-12-02) was trained on this package (external noise share 0.6).
- **Model selection:** gen_unseen2_dev, built from the new gen_dev lists (seed 2028), alongside validation,
  gen_unseen_dev and gen_multi_dev.
- **Never used in training or selection:** the new gen_test lists and G_unseen2_test (seed 2027).
  They are kept for the promotion test only. `nrc.data.extpool.check_noise_rels` and the package builder refuse any
  gen_dev, gen_test or excluded rel of the 6 corpora (tested by `scripts/gen/z10_leak_test.py`).

### Drive package `data_ext/pkg/nrc_ext_z10` (log logs/r2_ext_package_z10.txt)
- `librispeech/` (copy of z6): 2.602 GB.
- `noise_pool/`: 4.174 GB, 16,219 files over 6 corpora.
- `gen/` (3 dev sets): 0.158 GB.
- `MANIFEST.json`: 1,672 files.

**Total 6.934 GB.** Upload to `MyDrive/nrc_ext_z10`.

## z12 corpora (exp/r2-final, gru_v8p2z12a; 2026-12-04; pending verification)
Real recordings of people-rich places, to fill the babble / crowd gap. Prepared with
`python -I scripts/gen/prepare_corpora.py --corpus cochl_select cochl tau_select tau` → 16 kHz mono 16-bit
(44.1 kHz → resample_poly 160/441) under data_ext/{cochl,tau}/ with meta.csv. Only the selected archive members were read
by HTTP range (`scripts/gen/remote_zip.py fetch-split` for the Info-ZIP split archive, `fetch` for the TAU parts),
each member's CRC-32 and size checked; log logs/r2_z12/download.log.

| corpus | URL / version | licence | archive(s) | kept | files / hours | split (unit) → train_pool / gen_dev / gen_test |
|---|---|---|---|---|---|---|
| CochlScene v1.0.0 (Jeong & Park, APSIPA ASC 2022) | https://zenodo.org/records/7080122 | CC BY-SA 3.0 (Zenodo record) | CochlScene.z01–.z05 (10,737,418,240 B each) + .zip (172,984,028 B; md5 492b955f…), whole archive not downloaded | classes Cafe, Restaurant, CrowdedIndoor, SubwayStation, Street (crowdsourced smartphone recordings, Korea, 831 users), 3.0 h each, clips round-robin over submissions (crc32 order) | 5,400 / 15.0 h | user ID, sha1 mod 100 → 3,734 / 544 / 1,106 |
| TAU Urban Acoustic Scenes 2020 Mobile, development (Heittola, Mesaros & Virtanen, DCASE 2020) | https://zenodo.org/records/3819968 | Tampere University licence: non-commercial / academic research use only (Zenodo "other-nc") | TAU-urban-acoustic-scenes-2020-mobile-development.audio.1–16.zip (md5 = Zenodo) + meta.zip; selected members only | device a only; scenes airport, shopping_mall, metro_station, street_pedestrian, public_square, 2.0 h each (720 × 10 s), round-robin over recording locations | 3,600 / 10.0 h | recording location `scene-city-loc`, sha1 mod 100 → 2,570 / 323 / 707 |

Overlap: `python -I scripts/gen/check_overlap_new.py --tag z12` (logs/gen_overlap_z12.txt, logs/r2_z12/overlap.log).
The index holds all 8 corpora (every split, including gen_dev / gen_test / excluded files): 33,268 files.
- Challenge noise vs the new files: 1,460 queries, 0 matches (best BER 0.443).
- New-file windows vs everything (other users / locations only): 27,000 windows, 16 matches, all CochlScene vs CochlScene
  across different user IDs (8 pairs). Both members of each pair are excluded (splits/gen/excluded_z12.txt,
  overlap_matches_z12.csv); TAU 0. Positive control 33/40.
- The 18 older split lists are unchanged (asserted by make_splits.py).

### Use per split (z12)
- **Training:** `{cochl,tau}_train_pool.txt` minus the excluded files, in `nrc_ext_z12` (gru_v8p2z12a only;
  gru_v8p2z12b draws the six z10 corpora only and runs from `nrc_ext_z10` + `nrc_dev_z12`, which holds only
  gen_unseen3_dev, 657 files / 63.1 MB, built with `build_ext_package.py --name nrc_dev_z12 --dev-only`).
- **Model selection:** gen_unseen3_dev (328, seed 2030) from the new gen_dev lists, alongside validation, gen_unseen_dev,
  gen_multi_dev and gen_unseen2_dev.
- **Never used in training or selection:** the new gen_test lists and G_unseen3_test (328, seed 2029; cochl/tau 164/164,
  SNR −5/0/5/10). `check_noise_rels` refuses any gen_dev / gen_test / excluded rel of all 8 corpora
  (`scripts/gen/z12_leak_test.py`; logs/r2_z12/leak_test.log: 28 cases, 0 failures).

### Drive package `data_ext/pkg/nrc_ext_z12` (logs/r2_z12/package.log, logs/r2_ext_package_z12.txt)
Built 2026-12-04 at cab4d4f, streamed file by file with a free-memory check between corpora (min 3.42 GB free):
`python -I scripts/gen/build_ext_package.py --name nrc_ext_z12 --corpora all --dev-sets gen_unseen_dev gen_multi_dev
gen_unseen2_dev gen_unseen3_dev --libri-from data_ext/pkg/nrc_ext_z10 --same-rows-as data_ext/pkg/nrc_ext_z10`.
- `librispeech/` (copy of z10, hash-checked): 2.602 GB.
- `noise_pool/`: 6.191 GB, 22,523 files over 8 corpora (z10's 16,219 rows unchanged at the same positions, same
  samples; + cochl 3,734 files / 10.37 h, tau 2,570 files / 7.14 h = 2.017 GB, under the 3.0 GB budget).
- `gen/` (4 dev sets): 0.221 GB.
- `MANIFEST.json`: 2,337 files; `--verify`: 0 bad (logs/r2_z12/package_verify.log).

**Total 9.015 GB (8.396 GiB).** Upload to `MyDrive/nrc_ext_z12` (account A, gru_v8p2z12a). Account B (gru_v8p2z12b)
uses `MyDrive/nrc_ext_z10` + `MyDrive/nrc_dev_z12` (`data_ext/pkg/nrc_dev_z12`, 63.1 MB, gen_unseen3_dev only).

## exp/r2-ext / exp/r2-aug (2026-12-02): team-internal code from the CJY-noise-reduction branch (no new external data)
- **Source:** CHOI JUNYEONG (team 13), branch `CJY-noise-reduction` of the submission repo, commit e1ce987; team-internal,
  used with attribution (review: docs/cjy_review.md). Fetched read-only as `refs/remotes/cjy/CJY-noise-reduction`.
- **Ported:** `experiments/scripts/make_ood_eval_v3.py` (16 synthetic noise formulas + noise reverb) →
  `scripts/gen/make_v3_sets.py`. Ideas only (our code): time-shift TTA (`ensemble/mpsenet_infer.py`), stress-test types
  (HISTORY.md §5), synthetic noise / spectral shaping / babble mixing (`experiments/scripts/train_mpsenet_ft.py`).
- **Data:** none new. v3_dev (164, seed 3031) / v3_test (328, seed 3030) are synthetic noise on the 164 challenge
  validation clean files; stress (280, seed 3032) uses the validation clean and the existing gen_test noise lists only.
  All three are **evaluation only** (information, never for gating, selection or training). v3 is not a clean test
  for gru_v8p2z11a, which trains on synthetic noise of related kinds.
- **Training (exp/r2-aug):** gru_v8p2z11a synthesises noise on the fly (no files); gru_v8p2z11b's babble draws
  LibriSpeech utterances already in nrc_ext_z10 and challenge train clean. The Drive package is unchanged.

## exp/r2-ideas A0 (2026-12-04): pretrained reference MossFormerGAN_SE_16K (evaluation only)
- **Code:** ClearerVoice-Studio, https://github.com/modelscope/ClearerVoice-Studio @ 6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61,
  Apache-2.0, data_ext/repos/ClearerVoice-Studio (sparse checkout `clearvoice/`). Conda env `ext_cvs`, not in requirements*.txt.
- **Weights:** https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K revision dcb1b20e1e44d435090072ab9b223c792ea1f624,
  Apache-2.0; `last_best_checkpoint.pt` SHA-256 04bf00db575389e1ea8b1fcca48d9efcf073e50ad170e6dd5230df3bac98be27.
  Training data per the model card: "large scale datasets including open-sourced and private data" (not listed).
- **Use:** zero-shot inference on validation and G_unseen3_test only (scripts/gen/ext_infer.py), scored with eval.py as a
  calibration point for the hidden score (docs/exp_r2_ideas.md). Not trained on, not distilled from, not used for
  selection or gating, never part of main.py or any submission.

## exp/r2-combo C4 (2026-12-05): pretrained 16 kHz SE models screened against gru_v8p2z11a (evaluation only)
Use for all: zero-shot inference (scripts/gen/ext_infer.py, own conda envs, never in requirements*.txt) on gen_unseen3_dev and
validation only, scored with eval.py `--pred-dir` for the C4 oracle screen (docs/exp_r2_combo.md). Not trained on, not distilled
from, no test set scored, never part of main.py or any submission. The screen stopped (no oracle gain >= +0.05).
- **MossFormerGAN_SE_16K:** as in exp/r2-ideas A0 above (same code, weights, hash); added gen_unseen3_dev.
- **MP-SENet (DNS checkpoint):** https://github.com/yxlu-0102/MP-SENet @ 89932cf, MIT, `best_ckpt/g_best_dns`
  SHA-256 97a77ba67c5c484c65363bb703ea85962f773ca0819e22ce81b4ec33db5e7206 (DNS Challenge data per the repo). Env `ext_mpsenet`.
- **ZipEnhancer:** ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base (revision master, downloaded 2026-12-05 to
  data_ext/models/zipenhancer), Apache-2.0 per the model card, `pytorch_model.bin`
  SHA-256 b18896915e27a821585584221d0c0820f35e12145315ae3f1e73ccd5a68d195f; trained on DNS Challenge 2020 open data (model
  card). Code: modelscope 1.20.1 (pip). Env `ext_zip` (Python 3.10, torch 2.5.1+cpu).
- **FRCRN_SE_16K:** https://huggingface.co/alibabasglab/FRCRN_SE_16K revision 3766e6a64b0d8cb58f08d913d617bf129f11ed53,
  Apache-2.0, `last_best_checkpoint.pt` (161 MB) SHA-256 b22256adbb91b68cf5a3db8f6657a4fb17066eecd5f069803e59c186c1cf3ebb.
  Downloaded by ClearVoice; 2-file smoke test only (~45 s per 3 s file), excluded from the screen as infeasible.

## exp/r2-post (2026-12-07): post-filter on z11a (docs/exp_r2_post.md; pending verification)
- **Team 10 post-filters (P0, diagnostic only):** github.com/HDS-program/deep-learning-noise-reduction-challenge, tag
  submission-3b (commit 09d31fb5ca8baaa33d3a21904c4353f54bb98b8e), `denoise.py` + `weights/postnet_v2_seed0.pt`
  (SHA-256 4614c0e78ea15701d48065ec5c28f10b7c8e8341fd8af4cb3a663b54d96589dc), `postnet_v2aug_seed0.pt`
  (42ca920c6541fe2e934d10e6d3b2f0a79dd04ab5782401ca0f85086e3cd129eb), `postnet_v3_seed0.pt`
  (2a2831ee4b5025ccfebc58c582cac010ea55df98db537d200d8c2dfe230c030e). **No licence file** (GitHub API: license null), so
  no redistribution: kept in git-ignored data_ext/repos/team10_sub3b, loaded at run time by scripts/gen/r2_post_p0.py,
  run on cached z11a outputs of gen_unseen3_dev and validation only, scored with eval.py. Not trained on, not distilled
  from, never in main.py or any submission. Their own training data per their README: challenge train, remixed train
  noise, ESC-50.
- **MP-SENet g_best_dns and ZipEnhancer (P2 candidates; frozen):** same code, weights and hashes as exp/r2-combo C4 above.
  Use: (a) outputs on the training-cache mixtures (challenge train speech only) as P2 inputs, (b) cached outputs on
  gen_unseen3_dev / validation for checkpoint selection, (c) outputs on the eval sets for scoring. Both are copied into the
  Colab package data_ext/pkg/nrc_post (MP-SENet LICENSE included). Not fine-tuned. If P2 were ever promoted, their model
  code would have to be vendored into the submission with the licences (MIT / Apache-2.0) and the weights (9.1 / 8.4 MB).
- **Training noise:** challenge train noise + the nrc_ext_z10 train_pool (DEMAND, ESC-50, MUSAN, WHAM!, UrbanSound8K,
  FSD50K-eval; licences above). CochlScene / TAU are not used, so G_unseen3 stays an unseen noise family.

## promote/r2-post-p2 (2026-12-09): P2 in the submission path (main.py; pending team decision)
- **MP-SENet g_best_dns** (inference, frozen): code vendored from https://github.com/yxlu-0102/MP-SENet @ 89932cf (MIT, LICENSE
  copied to src/nrc/ext/mpsenet/), `models/model.py` + `models/transformer.py` with the training-only imports / functions removed
  (src/nrc/ext/mpsenet/SOURCE.md). Weights `best_ckpt/g_best_dns` ["generator"] -> `weights/mpsenet_dns.pt` (plain state_dict,
  9,134,725 B, SHA-256 760f80d394e61bb71d6dbab70c43ab168a9f5dd68bd6396aca9f2ac8b15ea180; source g_best_dns SHA-256 97a77ba67c5c484c…;
  every tensor bit-identical, scripts/convert_ext_weights.py). Training data (authors): DNS Challenge. Not fine-tuned.
- **ZipEnhancer** (inference, frozen): code vendored from modelscope 1.20.1 (pip; Apache-2.0, LICENSE text in
  src/nrc/ext/zipenhancer/; Zipformer parts carry the Xiaomi / k2-fsa Apache-2.0 notices), modelscope wrapper removed
  (src/nrc/ext/zipenhancer/SOURCE.md). Weights ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base `pytorch_model.bin`
  ["generator"] -> `weights/zipenhancer.pt` (8,332,385 B, SHA-256 f28f1c0513e5b54da9590a24b2d0caffbb8c665022ef5c8973d50278a5f18a09;
  source SHA-256 b18896915e27a821…). Training data (model card): DNS Challenge 2020. Not fine-tuned.
- **Use per split:** none of the two models saw challenge data in training. P2's post-filter (`weights/post_p2.pt`, own code and
  training, exp/r2-post) was trained on challenge train speech + challenge train noise + the nrc_ext_z10 train_pool (6 corpora above),
  checkpoint selected on gen_unseen3_dev only; validation for reference; gen_test sets for the gate only.
- **Redistribution:** MIT and Apache-2.0 both allow redistribution with the licence text and notices, which ship with the code in
  src/nrc/ext/ (and in the submission export). No download at inference; modelscope / datasets / pyarrow / librosa / einops are not
  inference dependencies.

## promote/r2-p2ens (2026-12-13): P2-ens in the submission path (team decision; rule fb938ce, gate exp/r2-gate3 9bcb494)
- **No new external data, code or pretrained weights.** P2-ens = the same frozen front end as P2 (gru_v8p2z11a, MP-SENet g_best_dns,
  ZipEnhancer; sources, licences and hashes in the promote/r2-post-p2 section above) + 5 post-filters of our own code and training whose
  output complex STFTs are averaged (equal weights, src/nrc/models/postfilt.py enhance_ens).
- **Post-filter weights** (171,093 params / 691,997 B each; torch.load weights_only=True):
  `weights/post_p2.pt` (P2, seed 2, step 1000; SHA-256 fa3e99feb6c7cf46…), `weights/post_p2_s1.pt` (seed 1, step 4000; 3ca8a910f6575323…),
  `weights/post_p2_s3.pt` (seed 3, step 3000; 4d03c9001f503053…), `weights/post_p2_s4.pt` (seed 4, step 1000; 427f34028ebae815…),
  `weights/post_p2_s5.pt` (seed 5, step 1000; 3604d45d46074a0d…). Members trained on Colab (notebooks/colab_p3.ipynb stage p2ens,
  configs/post/p2ens.yaml) on P2's 8000-mixture cache (chunks 000-031 only).
- **Use per split:** training data as P2 (challenge train speech + challenge train noise + the nrc_ext_z10 train_pool; no validation /
  dev / test audio); each member's checkpoint selected on gen_unseen3_dev only; validation reported, never used for selection;
  gen_test sets, validation, val_remix, gen_low and the level probe used once for the gate (docs/experiments/r2_p3.md).
- **Submission size:** 8 weight files, 57.7 MB in total, each < 50 MB (largest gru_v8p2z11a.pt 36.8 MB); plain git, no LFS.

## promote/r2-k4ch96 (2026-12-13): K4-ch96 in the submission path (exp/r2-k4loco; team decision incl. a level-probe exception)
- **TF-Locoformer (pretrained, frozen).** K. Saijo, G. Wichern, F. G. Germain, Z. Pan, J. Le Roux, "TF-Locoformer: Transformer with
  Local Modeling by Convolution for Speech Separation and Enhancement," IWAENC 2024. Mitsubishi Electric Research Laboratories (MERL).
  Code + weights: https://github.com/merlresearch/tf-locoformer, commit 7a615460d347ff7334a13dbb831d16280da72cdc, licence Apache-2.0.
  Weights: `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth` (Git LFS, 59,972,116 B, SHA-256
  6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666; DNS Challenge (Interspeech 2020) training data, per upstream);
  split bit-exactly into `weights/tfloco_dns_1.pt` (29,976,241 B, 5ca9f7a0af842133…) and `weights/tfloco_dns_2.pt` (29,974,125 B,
  d1e425f1d7bc6c9b…) by scripts/gen/convert_tfloco.py. Code vendored in src/nrc/ext/tflocoformer (SOURCE.md lists the changes:
  rotary-embedding-torch 0.9.2 subset re-written as plain PyTorch (MIT, Phil Wang), packaging / deprecated sdp_kernel removed).
  Used for inference only (4th fusion candidate); never trained here; no download at inference.
- **K=4 post-filter weights (team-internal).** `weights/post_k4_ch96.pt` (2,711,533 B, SHA-256 7a3275e28f741708…) =
  `docs/ideas/evidence/i15_k4_postfilter_wide/weights/post_k4_ch96_seed2_step6000.pt` of branch CJY-ideas (a55d483) of the submission
  repo, trained by CHOI JUNYEONG (team 13; ideas I13 / I15 / I01). Training data (per I13 / I15, not re-run here): 12,000 3 s mixtures;
  clean = challenge train 80 % + LibriSpeech 20 %; noise = challenge train 50 % + external pool 50 % (FSD50K train, ESC-50, MUSAN,
  NOISEX-92 14 types without babble, DEMAND train 9 environments); SNR centres {0, 5, 10, 15} dB ± 2.5, 20 % U(-5, 20).
  **NOISEX-92: licence not verified** (listed as unverified in the README). The teammate states that their evaluation noises (v5hu Hu B
  list, second half of babble, v4 noises) and validation audio were not used for training; step chosen on their v5hu set.
- **Use per split here:** validation, G_unseen3_test and the level probe used once for the gate (docs/experiments/r2_k4loco.md);
  no training. Output peak 0.9 normalisation (I01) lowers validation SNR to about -3.5 dB.
- **Submission size:** 6 weight files, each < 50 MB (largest gru_v8p2z11a.pt 36.8 MB); plain git, no LFS.
