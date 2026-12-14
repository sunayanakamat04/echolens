# EchoLens: Environmental Sound Recognition + Generative Augmentation (ESC-50)

Deep-learning pipeline that recognises 50 environmental sound classes on ESC-50
(2000 clips, 5 s each, 5 official folds). It compares seven recognition models
and tests whether generated audio can help the weakest classes.

All results use the official 5-fold cross-validation. Folds are never re-split,
and models are evaluated only after the last epoch. Metrics are computed on
predictions pooled over all 5 folds (40 clips per class).

Full technical report: [docs/report.md](docs/report.md)

## KPI targets

- Macro-F1 >= 85%
- Accuracy >= 87%
- Recall >= 75% for every class
- Inference <= 50 ms per clip, end to end (including preprocessing)

## Main result

**No single model meets all four KPIs on CPU.**

- **CLAP + linear** meets accuracy, macro-F1 and per-class recall
  (96.9%, 96.9%, worst class 80%). It is too slow on CPU (138 ms).
  On GPU the median is 44 ms, but the p95 is about 55 ms.
- **MobileNetV2** meets accuracy, macro-F1 and latency (92.0%, 92.0%, 25 ms CPU).
  It misses per-class recall: helicopter reaches only 60-75% depending on the run.
- **CNN14** meets accuracy and macro-F1, but is too slow on CPU (74.5 ms)
  and helicopter recall is 65%.

The weak classes are the "steady drone" sounds: helicopter, airplane, engine,
wind, washing machine.

## Comparison table

| Model | Acc % (+/- std) | Macro-F1 % | Worst class (recall %) | Classes <75% | Params (M) | CPU ms | GPU ms |
|---|---|---|---|---|---|---|---|
| MFCC + SVM | 56.4 +/- 3.1 | 55.6 | 15.0 (door_wood_creaks) | 40 | n/a | 7.5 | n/a |
| SmallCNN (scratch) | 86.8 +/- 2.0 | 86.7 | 52.5 (helicopter) | 6 | 1.19 | 15.9 | 3.5 |
| LightCNN (scratch) | 85.8 +/- 1.2 | 85.6 | 52.5 (helicopter) | 7 | 0.29 | 20.1 | 4.5 |
| MobileNetV2 (PANNs, fine-tuned) | 92.0 +/- 1.4 | 92.0 | 62.5 (helicopter) | 2 | 3.59 | 25.0 | 7.7 |
| CNN14 (PANNs, fine-tuned) | 95.4 +/- 1.6 | 95.4 | 65.0 (helicopter) | 1 | 79.78 | 74.5 | 9.8 |
| CLAP zero-shot | 90.3 +/- 0.7 | 89.8 | 32.5 (wind) | 6 | 28.19 | 138.5 | 43.9 |
| CLAP frozen + linear | 96.9 +/- 0.9 | 96.9 | 80.0 (helicopter) | 0 | 28.19 | 138.5 | 43.9 |
| Ensemble CNN14 + MNv2 | 94.8 +/- 0.9 | 94.8 | 60.0 (helicopter) | 1 | 83.36 | 99.5* | 17.4* |
| Ensemble MNv2 + CLAP linear | 97.4 +/- 0.9 | 97.3 | 77.5 (helicopter) | 0 | 31.78 | 163.5* | 51.6* |

KPI check (PASS/FAIL against each target):

| Model | Acc | F1 | Per-class recall | Latency CPU | Latency GPU |
|---|---|---|---|---|---|
| MFCC + SVM | FAIL | FAIL | FAIL | PASS | n/a |
| SmallCNN | FAIL (86.8) | PASS | FAIL | PASS | PASS |
| LightCNN | FAIL | PASS | FAIL | PASS | PASS |
| MobileNetV2 | PASS | PASS | FAIL | PASS | PASS |
| CNN14 | PASS | PASS | FAIL | FAIL | PASS |
| CLAP zero-shot | PASS | PASS | FAIL | FAIL | PASS |
| CLAP + linear | PASS | PASS | PASS | FAIL | PASS** |
| Ensemble CNN14 + MNv2 | PASS | PASS | FAIL | FAIL | PASS |
| Ensemble MNv2 + CLAP | PASS | PASS | PASS | FAIL | FAIL |

Notes:

- \* Ensemble latency is the sum of its parts. It is an estimate, not measured.
- \*\* The GPU median passes (43.9 ms) but the p95 is about 55 ms.
- Latency is the median of batch-1 runs, from audio file to prediction.
  It varies between sessions (CNN14 CPU: 71 to 95 ms across runs).
- Latency hardware: Intel Family 6 Model 183 (16 logical cores, 10 torch threads),
  RTX 4050 Laptop GPU, Windows 11, torch 2.6.0+cu124, Python 3.12.10.
  GPU runs use fp16, CPU runs use fp32.
- Full table: `results/comparison_table.md`.
- Ensembles are the mean of class probabilities. The best of about 25 combinations
  was looked at on the test folds, so ensemble numbers are optimistic.

## Figures

| | |
|---|---|
| Accuracy and macro-F1 | `figures/cmp_acc_f1.png` |
| Worst-class recall | `figures/cmp_min_recall.png` |
| Spread of per-class recall | `figures/cmp_recall_box.png` |
| Accuracy vs latency | `figures/cmp_acc_vs_latency.png` |
| Size, training time, GPU memory | `figures/cmp_size_time.png` |
| Confusion matrices (top 2) | `figures/cmp_cm_top2.png` |
| Overall trade-off (radar) | `figures/cmp_radar.png` |
| Synthetic-data ablation | 

## Generative component

Goal: help the weakest classes (helicopter, washing machine, airplane,
engine, wind) with generated audio.

1. **Own class-conditional VAE on log-mel spectrograms: failed.**
   Tried at three beta values (0.25, 2, 8). The output was blurry vertical
   stripes with no class dependence, unlike real clips. Documented as a
   negative result (`src/gen/cvae.py`, `figures/gen_cvae_*.png`).
2. **Pretrained AudioLDM (text-to-audio) + CLAP filter.** 48 clips were
   generated per weak class and kept only if CLAP ranked the intended class
   first with probability >= 0.5. Kept: helicopter 43/48, engine 20/48,
   wind 9/48, washing machine 0/48, airplane 0/48.
   Listening agreed with the filter on the rejected classes.
3. **Downstream test (MobileNetV2, 3 seeds per setting): no clear effect.**
   Helicopter recall was 64.2% (range 62.5 to 65.0) with real data only and
   65.8% (range 60.0 to 70.0) with real + kept synthetic clips. Accuracy did
   not change (92.1 to 92.3%). Seed-to-seed spread on helicopter is about 10
   points, larger than any effect.

The KPIs are met (or missed) by the classifier alone, not by the generator.
FAD (Frechet Audio Distance) was not computed.

## Demo

```
python -m src.train_final
python -m src.demo_app
```

- **Recognize tab:** upload a WAV or MP3. MobileNetV2 (trained on all 2000 clips) shows the top 5 classes and the time taken.
- Demo timing (`python -m src.time_demo`, RTX 4050, 5 s WAV, 100 runs, includes file read + resample, excludes the browser): median 9.6 to 11.1 ms in two runs, p95 15.2 to 19.4 ms, max 16.5 to 25.5 ms. Single readings in the browser varied (35 to 55 ms for 5 s clips, about 800 ms for 26 to 36 s MP3 files).
- **Generate tab:** type a sound description. AudioLDM makes 5 s of audio, then CLAP (zero-shot) and our MobileNetV2 each score it, side by side.
- The demo model has no held-out test set. The honest estimate is the 5-fold CV result (92.0% accuracy, worst class 62.5%).
- Microphone recording in the browser is untested. Record with another app and upload the file.

## Limitations

- Per-class recall is a noisy target: the worst of 50 classes with 40 clips
  each, so one clip is 2.5 points.
- Synthetic test: 3 seeds, one prompt set, 16 kHz generator output (real clips
  contain content above 8 kHz, which a classifier could use as a shortcut),
  and the CLAP filter may be partly circular if the generator's text encoder
  is from the same family (not verified).
- In one demo test, the prompt 'a washing machine running, drum spinning' gave a clip that sounded like knocking on a door. CLAP scored it as helicopter (99%) and our MobileNetV2 as door wood knock (34%). This is one clip and one seed. It suggests CLAP may accept any regular thumping as 'helicopter', so some of the 43 kept helicopter clips may not be real helicopters. This is untested.
- Pretraining overlap with ESC-50 has not been ruled out. PANNs was
  pretrained on AudioSet. We reviewed CLAP's model card, which mentions
  LAION-Audio-630K, but that alone does not establish that ESC-50 was
  excluded from this checkpoint's pretraining. The paper's data section
  and possible clip overlap still need checking.
  Source: [CLAP model card](https://huggingface.co/laion/clap-htsat-unfused).
- Latency uses random-initialised weights and the same 50 files cycled
  (warm file cache). CNN14 and CLAP CPU runs use fewer timed repeats.
- The first SmallCNN run gave 18.6% because of a bug (spectrogram features
  in fp16 and a batch-dependent dB floor). Fixed in commit dbd6f6a,
  corrected result 86.8%.

## Setup (Windows, Python 3.12)

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Dataset: clone https://github.com/karolpiczak/ESC-50 into `data\ESC-50`.
PANNs checkpoints (CNN14, MobileNetV2) go into `checkpoints\`.
CLAP (`laion/clap-htsat-unfused`) and AudioLDM (`cvssp/audioldm-s-full-v2`)
download automatically from Hugging Face.

## Reproduce

```
python -m src.data.check_data
python -m src.data.cache_audio
python -m src.models.mfcc_svm
python -m src.models.cnn_small
python -m src.models.cnn_light
python -m src.models.cnn14
python -m src.models.mobilenetv2
python -m src.models.mobilenetv2 --no_aug --name mnv2_noaug
python -m src.models.mobilenetv2 --freeze --name mnv2_frozen
python -m src.models.clap_probe
python -m src.benchmark_latency
python -m src.ensemble
python -m src.gen.make_synth
python -m src.synth_ablation
python -m src.compare_models
```

EDA notebook: `notebooks/01_eda.ipynb`.

## Status

- [x] Dataset check, EDA, shared evaluation code
- [x] Baselines: MFCC + SVM, SmallCNN
- [x] LightCNN, PANNs CNN14, PANNs MobileNetV2, CLAP (zero-shot and linear)
- [x] Latency benchmark, ensembles, full comparison with figures
- [x] Generative component: own VAE (failed), AudioLDM + CLAP filter, downstream ablation (no clear effect)
- [x] Final model (MobileNetV2) trained on all 2000 clips for the demo (weights stay local, not in git)
- [x] Gradio demo (Recognize and Generate tabs)
- [x] Technical report: [docs/report.md](docs/report.md) (draft, still needs a final read-through)
- [x] Final attempt to fix per-class recall KPI: mixup 0.4 tried, no help (90.85% accuracy, worst class 67.5%). Distillation not tried. MobileNetV2 still fails the per-class KPI
- [x] Ablations on MobileNetV2 (1 seed): no augmentation = no measurable change (91.95% vs 92.05%); frozen backbone = clearly worse (87.5%, helicopter 47.5%)
- [ ] Not done: AST, FAD, distillation, more seeds
