# EchoLens: Environmental Sound Recognition + Generative Augmentation (ESC-50)

End-to-end deep-learning pipeline that classifies 50 environmental sound classes on ESC-50 (2000 clips, 5 s each, 5 official folds) and tests whether generated audio can help the weakest classes.

![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-ee4c2c)
![Dataset](https://img.shields.io/badge/Dataset-ESC--50-green)
![Status](https://img.shields.io/badge/Status-Complete%20(draft%20report)-yellow)

All results use the official 5-fold cross-validation. Folds are never re-split, and models are evaluated only after the last epoch. Metrics are computed on predictions pooled over all 5 folds (40 clips per class).

## Table of Contents

- [Quick Links](#quick-links)
- [KPI Targets](#kpi-targets)
- [Results at a Glance](#results-at-a-glance)
- [Pipeline Architecture](#pipeline-architecture)
- [The Models](#the-models)
- [Graphical Comparison](#graphical-comparison)
- [Generative Component](#generative-component)
- [Ablations](#ablations)
- [Demo](#demo)
- [Limitations](#limitations)
- [Setup and Reproduce](#setup-and-reproduce)
- [Status](#status)
- [Contributors](#contributors)

## Quick Links

- Full report (draft): [docs/report.md](docs/report.md)
- Exploratory data analysis: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)
- Full comparison table: [results/comparison_table.md](results/comparison_table.md)
- GitHub repository: https://github.com/vaibhavbutul-work/echolens

## KPI Targets

| KPI | Target | Notes |
|---|---|---|
| Macro-F1 | >= 85% | Pooled over all 5 folds |
| Accuracy | >= 87% | Pooled over all 5 folds |
| Per-class recall | >= 75% | Every class of the 50 classes |
| Inference latency | <= 50 ms | Per clip, end to end including preprocessing |

## Results at a Glance

| Model | Macro-F1 % | Accuracy % | Min Recall % | CPU ms | GPU ms | F1 >= 85 | Acc >= 87 | Min Recall >= 75 | CPU <= 50 | GPU <= 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| MFCC + SVM | 55.6 | 56.4 | 15.0 | 7.5 | n/a | :x: | :x: | :x: | :white_check_mark: | NOT MEASURED |
| SmallCNN | 86.7 | 86.8 | 52.5 | 15.9 | 3.5 | :white_check_mark: | :x: | :x: | :white_check_mark: | :white_check_mark: |
| LightCNN | 85.6 | 85.8 | 52.5 | 20.1 | 4.5 | :white_check_mark: | :x: | :x: | :white_check_mark: | :white_check_mark: |
| MobileNetV2 (PANNs) | 92.0 | 92.0 | 62.5 | 25.0 | 7.7 | :white_check_mark: | :white_check_mark: | :x: | :white_check_mark: | :white_check_mark: |
| CNN14 (PANNs) | 95.4 | 95.4 | 65.0 | 74.5 | 9.8 | :white_check_mark: | :white_check_mark: | :x: | :x: | :white_check_mark: |
| CLAP zero-shot | 89.8 | 90.3 | 32.5 | 138.5 | 43.9 | :white_check_mark: | :white_check_mark: | :x: | :x: | :white_check_mark: |
| CLAP + linear probe | 96.9 | 96.9 | 80.0 | 138.5 | 43.9 | :white_check_mark: | :white_check_mark: | :white_check_mark: | :x: | :white_check_mark:** |
| Ensemble CNN14 + MNv2 | 94.8 | 94.8 | 60.0 | 99.5* | 17.4* | :white_check_mark: | :white_check_mark: | :x: | :x: | :white_check_mark: |
| Ensemble MNv2 + CLAP linear | 97.3 | 97.4 | 77.5 | 163.5* | 51.6* | :white_check_mark: | :white_check_mark: | :white_check_mark: | :x: | :x: |

- **No single model meets all four KPIs on CPU.** MobileNetV2 passes accuracy, macro-F1, and latency (92.0%, 92.0%, 25.0 ms CPU) but misses per-class recall on helicopter (62.5%) and one other class; CLAP + linear meets all three quality KPIs (96.9%, 96.9%, worst class 80.0%) but takes 138.5 ms on CPU.
- **The weak classes are steady drone-like sounds** (our interpretation): `helicopter`, `airplane`, `engine`, `wind`, and `washing_machine`.
- **The generator had no clear effect; the own cVAE failed (negative result).** AudioLDM + CLAP filtering did not measurably improve MobileNetV2 recall, and FAD (Frechet Audio Distance) was not computed.
- **Ensemble numbers are optimistic:** the best of about 25 combinations was picked on the test folds, and ensemble latency is a sum of member latencies rather than a measured value.

Footnotes and measurement details:

- `*` Ensemble latency is a sum of member latencies, not a measured value.
- `**` CLAP + linear probe: median GPU latency passes (43.9 ms); p95 is 54.7 ms (about 55 ms).
- Latency is the median of batch-1 runs, from audio file to prediction. It varies between sessions (CNN14 CPU: 71 to 95 ms across runs).
- Hardware: Intel Family 6 Model 183 (16 logical cores, 10 torch threads), RTX 4050 Laptop GPU, Windows 11, torch 2.6.0+cu124, Python 3.12.10. GPU runs use fp16, CPU runs use fp32.

## Pipeline Architecture

Classification pipeline:

```mermaid
flowchart LR
    A["Audio file 5 s"] --> B["Resample 32 kHz or 48 kHz"]
    B --> C["Log-mel or MFCC or CLAP features"]
    C --> D["Classifier model"]
    D --> E["50-class probabilities"]
```

Generative augmentation branch:

```mermaid
flowchart LR
    A["Text prompt"] --> B["AudioLDM generator"]
    B --> C["CLAP zero-shot filter"]
    C --> D["Kept synthetic clips"]
    D --> E["Added to training folds only"]
```

## The Models

We evaluate **six models plus two ensembles** (`MFCC+SVM`, `SmallCNN`, `LightCNN`, `MobileNetV2`, `CNN14`, `CLAP` zero-shot and linear probe; ensembles `CNN14+MNv2` and `MNv2+CLAP`).

### MFCC + SVM

40 MFCCs summarised by mean, std, min, and max, plus delta mean and std (240 features per clip). Standardised with `StandardScaler` and classified with an RBF-kernel `SVC` (`C=10`).

```mermaid
flowchart LR
    A["32 kHz audio"] --> B["40 MFCCs and deltas"]
    B --> C["240 summary stats"]
    C --> D["StandardScaler"]
    D --> E["RBF SVM C=10"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| n/a (1992 support vectors) | 4.7 | 7.5 | n/a |

### SmallCNN

VGG-style CNN built from scratch with four blocks of two 3x3 convolutions (`BatchNorm2d`, `ReLU`, `AvgPool2d`), frequency mean, time max+mean pooling, `Dropout(0.3)`, and a linear 50-class head. First run gave 18.6% due to an fp16/dB-floor bug fixed in commit `dbd6f6a` (corrected result: 86.8%).

```mermaid
flowchart LR
    A["Log-mel 64 bins"] --> B["BatchNorm2d"]
    B --> C["4 Conv2d blocks 32 to 256"]
    C --> D["Freq mean and time max+mean"]
    D --> E["Dropout 0.3 and Linear 50"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 1.19 | 4.8 | 15.9 | 3.5 |

### LightCNN

Depthwise-separable CNN from scratch (width multiplier 1.0): 3x3 stem followed by four blocks of two 3x3 depthwise + 1x1 pointwise convolutions and `AvgPool2d`, frequency mean, time max+mean pooling, `Dropout(0.3)`, and a linear 50-class head. Smallest model at 1.2 MB, though slower on CPU than SmallCNN.

```mermaid
flowchart LR
    A["Log-mel 64 bins"] --> B["BatchNorm2d and 3x3 stem"]
    B --> C["4 DSConv blocks 64 to 256"]
    C --> D["Freq mean and time max+mean"]
    D --> E["Dropout 0.3 and Linear 50"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 0.29 | 1.2 | 20.1 | 4.5 |

### MobileNetV2 (PANNs)

AudioSet-pretrained PANNs MobileNetV2 fine-tuned end to end (`AdamW`, backbone lr `5e-4`, head `10x`). Primary deployable model on CPU (25.0 ms), missing only the per-class recall KPI.

```mermaid
flowchart LR
    A["32 kHz audio"] --> B["64-mel log-mel and SpecAugment"]
    B --> C["BatchNorm2d"]
    C --> D["MobileNetV2 backbone"]
    D --> E["Mel mean and time max+mean"]
    E --> F["Dropout fc1 Dropout Linear 50"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 3.59 | 18.9 | 25.0 | 7.7 |

### CNN14 (PANNs)

AudioSet-pretrained 14-layer PANNs CNN (6 `ConvBlock` stages, 64 to 2048 channels) fine-tuned end to end. Reaches 95.4% accuracy, but exceeds the 50 ms CPU latency limit at 74.5 ms.

```mermaid
flowchart LR
    A["32 kHz audio"] --> B["64-mel log-mel and SpecAugment"]
    B --> C["BatchNorm2d"]
    C --> D["6 ConvBlocks 64 to 2048"]
    D --> E["Mel mean and time max+mean"]
    E --> F["Dropout fc1 Dropout Linear 50"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 79.78 | 323.5 | 74.5 | 9.8 |

### CLAP Zero-Shot

Frozen `laion/clap-htsat-unfused` at 48 kHz using prompt `"This is a sound of {class}."` with no ESC-50 training labels. Strong overall accuracy (90.3%), but `wind` drops to 32.5% recall.

```mermaid
flowchart LR
    A["48 kHz audio"] --> B["CLAP audio encoder"]
    C["Class prompts"] --> D["CLAP text encoder"]
    B --> E["Cosine similarity"]
    D --> E
    E --> F["50-class probabilities"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 28.19 | 112.8 | 138.5 | 43.9 |

### CLAP + Linear Probe

Frozen `laion/clap-htsat-unfused` 48 kHz audio embeddings standardised with `StandardScaler` and classified by `LogisticRegression` (`C=1`, `max_iter=3000`) per fold. Only single model with every class >= 75% recall (worst class 80.0%).

```mermaid
flowchart LR
    A["48 kHz audio"] --> B["Frozen CLAP audio encoder"]
    B --> C["StandardScaler"]
    C --> D["LogisticRegression C=1"]
    D --> E["50-class probabilities"]
```

| Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|
| 28.19 | 112.8 | 138.5 | 43.9 (p95 54.7) |

### Ensembles

Equal-weight mean of out-of-fold class probabilities across pairs of models (`CNN14 + MobileNetV2` and `MobileNetV2 + CLAP linear`). Numbers are optimistic because the best of about 25 combinations was checked on the test folds.

```mermaid
flowchart LR
    A["Model 1 probabilities"] --> C["Mean of class probabilities"]
    B["Model 2 probabilities"] --> C
    C --> D["Final class prediction"]
```

| Ensemble | Params (M) | Size (MB) | CPU ms | GPU ms |
|---|---|---|---|---|
| CNN14 + MobileNetV2 | 83.36* | 342.4* | 99.5* | 17.4* |
| MobileNetV2 + CLAP linear | 31.78* | 131.7* | 163.5* | 51.6* |

`*` Sum of member values (estimates, not measured).

## Graphical Comparison

![Accuracy and macro-F1 across all models](figures/cmp_acc_f1.png)
*Pooled 5-fold accuracy (with fold standard deviation) and macro-F1 for all six models and two ensembles.*

![Worst-class recall per model](figures/cmp_min_recall.png)
*Recall of the single worst-performing class for each model against the 75% KPI threshold.*

![Spread of per-class recall](figures/cmp_recall_box.png)
*Distribution of recall across all 50 ESC-50 classes for each model.*

![Accuracy vs end-to-end latency](figures/cmp_acc_vs_latency.png)
*Accuracy versus batch-1 end-to-end CPU (filled) and GPU (hollow) latency on a log scale.*

![Model size, training time, and peak GPU memory](figures/cmp_size_time.png)
*Model size on disk, training time per fold, and peak GPU training memory where measured.*

![Confusion matrices of the two most accurate single models](figures/cmp_cm_top2.png)
*Row-normalised 50-class confusion matrices for CLAP + linear (96.9%) and CNN14 (95.4%).*

![Overall trade-off radar chart](figures/cmp_radar.png)
*Five-axis trade-off comparing macro-F1, accuracy, worst-class recall, CPU speed, and model size.*

### Full Comparison Table

| Model | Params (M) | Size (MB) | CPU ms | GPU ms | Macro-F1 % | Accuracy % (+/- std) | Min Recall % (class) | Classes <75% |
|---|---|---|---|---|---|---|---|---|
| MFCC + SVM | n/a | 4.7 | 7.5 | n/a | 55.6 | 56.4 +/- 3.1 | 15.0 (door_wood_creaks) | 40 |
| SmallCNN (scratch) | 1.19 | 4.8 | 15.9 | 3.5 | 86.7 | 86.8 +/- 2.0 | 52.5 (helicopter) | 6 |
| LightCNN (scratch) | 0.29 | 1.2 | 20.1 | 4.5 | 85.6 | 85.8 +/- 1.2 | 52.5 (helicopter) | 7 |
| MobileNetV2 (PANNs, fine-tuned) | 3.59 | 18.9 | 25.0 | 7.7 | 92.0 | 92.0 +/- 1.4 | 62.5 (helicopter) | 2 |
| CNN14 (PANNs, fine-tuned) | 79.78 | 323.5 | 74.5 | 9.8 | 95.4 | 95.4 +/- 1.6 | 65.0 (helicopter) | 1 |
| CLAP zero-shot | 28.19 | 112.8 | 138.5 | 43.9 | 89.8 | 90.3 +/- 0.7 | 32.5 (wind) | 6 |
| CLAP frozen + linear | 28.19 | 112.8 | 138.5 | 43.9 | 96.9 | 96.9 +/- 0.9 | 80.0 (helicopter) | 0 |
| Ensemble CNN14 + MNv2 | 83.36* | 342.4* | 99.5* | 17.4* | 94.8 | 94.8 +/- 0.9 | 60.0 (helicopter) | 1 |
| Ensemble MNv2 + CLAP linear | 31.78* | 131.7* | 163.5* | 51.6* | 97.3 | 97.4 +/- 0.9 | 77.5 (helicopter) | 0 |

Full table: [results/comparison_table.md](results/comparison_table.md).

## Generative Component

Goal: help the weakest classes (`helicopter`, `washing_machine`, `airplane`, `engine`, `wind`) with generated audio.

1. **Own class-conditional VAE on log-mel spectrograms: failed.** Tried at three beta values (`0.25`, `2`, `8`). The output was blurry vertical stripes with no class dependence, unlike real clips. Documented as a negative result ([src/gen/cvae.py](src/gen/cvae.py)).

![cVAE samples beta 0.25](figures/gen_cvae_fold1.png)
*Real vs cVAE-generated log-mel spectrograms at beta 0.25 (fold 1).*

![cVAE samples beta 2](figures/gen_cvae_b2_fold1.png)
*Real vs cVAE-generated log-mel spectrograms at beta 2 (fold 1).*

![cVAE samples beta 8](figures/gen_cvae_b8_fold1.png)
*Real vs cVAE-generated log-mel spectrograms at beta 8 (fold 1).*

2. **Pretrained AudioLDM (`cvssp/audioldm-s-full-v2`) + CLAP filter.** 48 clips were generated per weak class (240 total) and kept only if CLAP ranked the intended class first with probability >= 0.5. Listening agreed with the filter on the rejected classes.

| Weak Class | Kept / Generated |
|---|---|
| helicopter | 43/48 |
| engine | 20/48 |
| wind | 9/48 |
| washing_machine | 0/48 |
| airplane | 0/48 |

3. **Downstream test (MobileNetV2, 3 seeds per setting): no clear effect.** Helicopter recall was 64.2% (range 62.5 to 65.0) with real data only and 65.8% (range 60.0 to 70.0) with real + kept synthetic clips (72 clips). Accuracy did not change (92.1 to 92.3%). Seed-to-seed spread on helicopter is about 10 points, larger than any effect.

![Synthetic data ablation](figures/synth_ablation.png)
*MobileNetV2 accuracy, helicopter recall, washing machine recall, and minimum class recall across real-only, real+kept (3 seeds), and real+all (1 seed).*

**Verdict: no clear effect.** The KPIs are met (or missed) by the classifier alone, not by the generator. FAD (Frechet Audio Distance) was not computed.

## Ablations

All non-synthetic ablations (`mixup 0.4`, `no augmentation`, `frozen backbone`) and `real + all` used a **single seed** (`seed 0`); `real only` and `real + kept` used **3 seeds** (`0, 1, 2`). See [docs/report.md](docs/report.md) Sections 5.3 and 6 for full details.

| Setting | Accuracy % | Macro-F1 % | Worst Class (recall %) | Classes <75% |
|---|---|---|---|---|
| Baseline (real only, seed 0) | 92.05 | 92.0 | 62.5 (helicopter) | 2 |
| Synthetic: real only (3 seeds) | 92.05 / 92.50 / 92.05 | 92.0 (seed 0) | 62.5 / 65.0 / 65.0 | 2 / 2 / 3 |
| Synthetic: real + kept (72 clips, 3 seeds) | 92.00 / 92.15 / 92.25 | 91.99 / 92.12 / 92.21 | 70.0 / 67.5 / 60.0 | 3 / 2 / 1 |
| Synthetic: real + all (240 clips, 1 seed) | 92.35 | 92.34 | 70.0 (washing_machine) | 1 |
| Mixup 0.4 (1 seed) | 90.85 | 90.83 | 67.5 (helicopter, washing_machine) | 3 |
| No augmentation (1 seed) | 91.95 | 91.9 | 62.5 (helicopter) | 2 |
| Frozen backbone, head only (1 seed) | 87.5 | 87.35 | 47.5 (helicopter) | 4 |

## Demo

<!-- Demo GIF: record the Gradio demo and save as docs/demo.gif, then embed it here -->

```bash
python -m src.train_final
python -m src.demo_app
```

- **Recognize tab:** upload a WAV or MP3. MobileNetV2 (trained on all 2000 clips) shows the top 5 classes and the time taken.
- **Generate tab:** type a sound description. AudioLDM makes 5 s of audio, then CLAP (zero-shot) and our MobileNetV2 each score it, side by side.
- **Demo timing** (`python -m src.time_demo`, RTX 4050, 5 s WAV, 100 runs, includes file read + resample, excludes the browser): median 9.6 to 11.1 ms in two runs, p95 15.2 to 19.4 ms, max 16.5 to 25.5 ms. Single readings in the browser varied (35 to 55 ms for 5 s clips, about 800 ms for 26 to 36 s MP3 files).
- The demo model is trained on all 2000 clips and has **no held-out test set**. The honest estimate is the 5-fold CV result (92.0% accuracy, worst class 62.5%).
- Microphone recording in the browser is untested. Record with another app and upload the file.

## Limitations

- **No single model meets all four KPIs on CPU.**
- **Generator had no clear effect; own cVAE failed.**
- **Ensemble numbers are optimistic:** about 25 combinations were checked on the test folds, and ensemble latency is a sum rather than measured.
- **Per-class recall is noisy:** 40 clips per class means 1 clip = 2.5 percentage points.
- **Possible pretraining overlap with ESC-50 is not ruled out.** PANNs was pretrained on AudioSet. We reviewed CLAP's model card, which mentions LAION-Audio-630K, but that alone does not establish that ESC-50 was excluded from this checkpoint's pretraining. The paper's data section and possible clip overlap still need checking. Source: [CLAP model card](https://huggingface.co/laion/clap-htsat-unfused).
- **First SmallCNN bug:** the first SmallCNN run gave 18.6% because of a bug (spectrogram features in fp16 and a batch-dependent dB floor). Fixed in commit `dbd6f6a`; corrected result 86.8%.
- **Weak classes are mostly steady, drone-like sounds** (our interpretation).
- **Demo model has no held-out test set; microphone path is untested.**
- **Ablations used a single seed** (`mixup 0.4`, `no augmentation`, `frozen backbone`, `real + all`).
- **Synthetic test caveats:** 3 seeds, one prompt set, 16 kHz generator output (real clips contain content above 8 kHz, which a classifier could use as a shortcut), and the CLAP filter may be partly circular if the generator's text encoder is from the same family (not verified). In one demo test, `'a washing machine running, drum spinning'` sounded like knocking on a door; CLAP scored it as helicopter (99%) and MobileNetV2 as door wood knock (34%), suggesting CLAP may accept any regular thumping as helicopter (untested).
- **Latency caveats:** timed with random-initialised weights and the same 50 files cycled (warm file cache). CNN14 and CLAP CPU runs use fewer timed repeats.

## Setup and Reproduce

Setup (Windows, Python 3.12):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Dataset: clone https://github.com/karolpiczak/ESC-50 into `data\ESC-50`.
PANNs checkpoints (CNN14, MobileNetV2) go into `checkpoints\`.
CLAP (`laion/clap-htsat-unfused`) and AudioLDM (`cvssp/audioldm-s-full-v2`) download automatically from Hugging Face.

Reproduce:

```bash
python -m src.data.check_data
python -m src.data.cache_audio
python -m src.models.mfcc_svm
python -m src.models.cnn_small
python -m src.models.cnn_light
python -m src.models.cnn14
python -m src.models.mobilenetv2
python -m src.models.mobilenetv2 --no_aug --name mnv2_noaug
python -m src.models.mobilenetv2 --freeze --name mnv2_frozen
python -m src.models.mobilenetv2 --mixup 0.4 --name mnv2_mixup04
python -m src.models.clap_probe
python -m src.benchmark_latency
python -m src.benchmark_clap
python -m src.ensemble
python -m src.compare_models
python -m src.analyze_errors
python -m src.weak_report
python -m src.gen.cvae
python -m src.gen.make_synth
python -m src.models.mobilenetv2 --synth kept --name mnv2_synth_kept
python -m src.models.mobilenetv2 --synth all --name mnv2_synth_all
python -m src.synth_ablation
python -m src.train_final
python -m src.time_demo
python -m src.demo_app
```

Note: the full chain was not re-run from scratch on a clean machine. EDA notebook: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## Status

- [x] Dataset check, EDA, shared evaluation code ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb))
- [x] Baselines: MFCC + SVM, SmallCNN
- [x] LightCNN, PANNs CNN14, PANNs MobileNetV2, CLAP (zero-shot and linear)
- [x] Latency benchmark, ensembles, full comparison with figures
- [x] Generative component: own VAE (failed), AudioLDM + CLAP filter, downstream ablation (no clear effect)
- [x] Final model (MobileNetV2) trained on all 2000 clips for the demo (weights stay local, not in git)
- [x] Gradio demo (Recognize and Generate tabs)
- [x] Technical report: [docs/report.md](docs/report.md) (draft, still needs a final read-through). The report is a draft that still needs a final read-through.
- [x] Final attempt to fix per-class recall KPI: mixup 0.4 tried, no help (90.85% accuracy, worst class 67.5%). Distillation not tried. MobileNetV2 still fails the per-class KPI
- [x] Ablations on MobileNetV2 (1 seed): no augmentation = no measurable change (91.95% vs 92.05%); frozen backbone = clearly worse (87.5%, helicopter 47.5%)
- [ ] Not done: AST, FAD, distillation, more seeds

## Contributors

- [sunayanakamat04](https://github.com/sunayanakamat04) (Sunayana Kamat)
- [vaibhavbutul-work](https://github.com/vaibhavbutul-work)
