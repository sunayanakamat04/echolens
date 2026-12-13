# EchoLens: Environmental Sound Recognition + Generative Augmentation (ESC-50)

Deep-learning pipeline that recognises 50 environmental sound classes on ESC-50
(2000 clips, 5 s each, 5 official folds). It compares seven recognition models
and tests whether generated audio can help the weakest classes.

All results use the official 5-fold cross-validation. Folds are never re-split,
and models are evaluated only after the last epoch. Metrics are computed on
predictions pooled over all 5 folds (40 clips per class).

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