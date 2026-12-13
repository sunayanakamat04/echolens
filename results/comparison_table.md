| Model | Accuracy (%) | Macro-F1 (%) | Worst class (recall %) | Classes <75% | Params (M) | Size (MB) | CPU ms | GPU ms | Train s/fold |
|---|---|---|---|---|---|---|---|---|---|
| MFCC+SVM | 56.4 +/- 3.1 | 55.6 | 15.0 (door_wood_creaks) | 40 | n/a | 4.7 | 7.5 | n/a | n/a |
| SmallCNN | 86.8 +/- 2.0 | 86.7 | 52.5 (helicopter) | 6 | 1.19 | 4.8 | 15.9 | 3.5 | n/a |
| LightCNN | 85.8 +/- 1.2 | 85.6 | 52.5 (helicopter) | 7 | 0.29 | 1.2 | 20.1 | 4.5 | 243 |
| MobileNetV2 | 92.0 +/- 1.4 | 92.0 | 62.5 (helicopter) | 2 | 3.59 | 18.9 | 25.0 | 7.7 | 245 |
| CNN14 | 95.4 +/- 1.6 | 95.4 | 65.0 (helicopter) | 1 | 79.78 | 323.5 | 74.5 | 9.8 | 577 |
| CLAP zero-shot | 90.3 +/- 0.7 | 89.8 | 32.5 (wind) | 6 | 28.19 | 112.8 | 138.5 | 43.9 | n/a |
| CLAP + linear | 96.9 +/- 0.9 | 96.9 | 80.0 (helicopter) | 0 | 28.19 | 112.8 | 138.5 | 43.9 | n/a |
| Ens CNN14+MNv2 | 94.8 +/- 0.9 | 94.8 | 60.0 (helicopter) | 1 | 83.36 | 342.4 | 99.5 | 17.4 | n/a |
| Ens MNv2+CLAP | 97.4 +/- 0.9 | 97.3 | 77.5 (helicopter) | 0 | 31.78 | 131.7 | 163.5 | 51.6 | n/a |

KPI check (accuracy >= 87, macro-F1 >= 85, every class recall >= 75, latency <= 50 ms per clip end to end, batch 1):

| Model | Acc | F1 | Per-class recall | Latency CPU | Latency GPU |
|---|---|---|---|---|---|
| MFCC+SVM | FAIL | FAIL | FAIL | PASS | n/a |
| SmallCNN | FAIL | PASS | FAIL | PASS | PASS |
| LightCNN | FAIL | PASS | FAIL | PASS | PASS |
| MobileNetV2 | PASS | PASS | FAIL | PASS | PASS |
| CNN14 | PASS | PASS | FAIL | FAIL | PASS |
| CLAP zero-shot | PASS | PASS | FAIL | FAIL | PASS |
| CLAP + linear | PASS | PASS | PASS | FAIL | PASS |
| Ens CNN14+MNv2 | PASS | PASS | FAIL | FAIL | PASS |
| Ens MNv2+CLAP | PASS | PASS | PASS | FAIL | FAIL |

Ensemble latency, size and params are sums of the parts (estimates, not measured).
Latency is the median of from_file runs; it varies between sessions.
