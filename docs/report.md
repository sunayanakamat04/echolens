# EchoLens: Environmental Sound Recognition on ESC-50

Project A2. Classifier comparison with a generative component.

Repo: https://github.com/vaibhavbutul-work/echolens

## 1. Goal and KPIs

We build an end-to-end pipeline that classifies 5-second
environmental sound clips into 50 classes. We compare several
models and test whether generated audio can help the weakest
classes.

The project targets four KPIs:

|KPI|Target|
|-|-|
|Macro-F1|at least 85%|
|Accuracy|at least 87%|
|Per-class recall|at least 75% for every class|
|Inference time|at most 50 ms per clip, end to end|

Inference time includes loading and preprocessing the audio.
The hardware is stated with every latency number.

## 2. Data and evaluation protocol

**Dataset.** ESC-50: 2000 clips, 50 classes, 40 clips per class,
5 s each, 44.1 kHz mono. The dataset ships with 5 official folds
of 400 clips each.

**Preprocessing.** All audio is resampled once to 32 kHz and
cached. CLAP needs 48 kHz, so it gets its own resampled input.

**Protocol.**
* We use the official 5 folds. We never use random splits.
* For each fold, we train on the other 4 folds and test on this one.
* We pool the 5 sets of test predictions (2000 clips) and compute
all metrics on the pooled predictions.
* The accuracy "±" is the standard deviation across the 5 folds.
* Every model is evaluated once, after the last training epoch.
There is no early stopping and no checkpoint picking on the
test fold.
* Any changed setting is run under a separate name, and we report
both the old and the new result.

**Per-class recall.** Each class has 40 clips, so one clip is
2.5 percentage points of recall. This makes the per-class KPI
very sensitive to single clips.

## 3. Models and progression

We evaluated several architectures from simple baselines to
pretrained foundation models:

1. **MFCC + SVM**: 40 MFCCs per clip, summarised over time by
   mean, std, min and max, plus the mean and std of their deltas
   (240 numbers per clip). The features are standardised and fed
   to an RBF-kernel SVM (C=10). Reaches 56.4% accuracy.
2. **SmallCNN**: a VGG-style CNN built from scratch (1.19 M
   params). It stacks blocks of two 3x3 conv layers (each with
   BatchNorm and ReLU) and ends in a linear layer from 256
   features to 50 classes. Input is a log-mel spectrogram. *Bug
   fix documented:* an early run scored only 18.6% because the
   log-mel features were computed in fp16 under autocast and the
   dB floor (top_db) depended on the batch. Computing log-mel in
   fp32 with a per-clip dB floor fixed it. Accuracy is now
   86.8%.
3. **LightCNN**: the same idea with depthwise-separable
   convolutions (a 3x3 depthwise conv followed by a 1x1
   pointwise conv) and a width multiplier. It has 0.29 M params
   and 1.2 MB, our smallest model, and reaches 85.8% accuracy.
   Its CPU time (20.1 ms) is higher than SmallCNN (15.9 ms). We
   did not profile why; depthwise convolutions are often less
   efficient per FLOP on CPUs.
4. **MobileNetV2 (PANNs)**: Pretrained on AudioSet at 32 kHz
  (3.59 M params). Fine-tuned end-to-end with AdamW, lr 5e-4
  (backbone) and 5e-3 (head), OneCycleLR scheduler, SpecAugment,
  and label smoothing 0.1. Reaches 92.0% accuracy in 25.0 ms on CPU.
  This is our primary deployable model.
5. **CNN14 (PANNs)**: A large 14-layer CNN pretrained on AudioSet
  (79.78 M params). Reaches 95.4% accuracy, but CPU inference is
  74.5 ms, exceeding the 50 ms budget.
6. **CLAP zero-shot**: the pretrained `laion/clap-htsat-unfused`
   model. Each class name (underscores replaced by spaces) is
   put into the prompt template "This is a sound of {}." and the
   clip is assigned to the closest text embedding. No ESC-50
   labels are used. It reaches 90.3% accuracy, but wind drops to
   32.5% recall.
7. **CLAP + linear probe**: CLAP audio embeddings (audio
   resampled to 48 kHz), standardised, then a logistic
   regression (C=1.0, max_iter 3000) fitted on each fold
   training set only. It reaches 96.9% accuracy and is the only
   single model with every class at or above 75% recall. Its CPU
   latency is 138.5 ms.
8. **Ensembles**: Equal-weight average of out-of-fold probability
  vectors. Combining MobileNetV2 and CLAP gives 97.4% accuracy,
  but combines the latency of both.

## 4. Main results and KPI evaluation

### 5-fold cross-validation comparison

| Model | Acc % (±std) | Macro-F1 | Worst class (recall %) | Classes <75% | Params | Size | CPU ms | GPU ms |
|---|---|---|---|---|---|---|---|---|
| MFCC+SVM | 56.4 ±3.1 | 55.6 | 15.0 (door_wood_creaks) | 40 | n/a | 4.7 MB | 7.5 | n/a |
| SmallCNN | 86.8 ±2.0 | 86.7 | 52.5 (helicopter) | 6 | 1.19 M | 4.8 MB | 15.9 | 3.5 |
| LightCNN | 85.8 ±1.2 | 85.6 | 52.5 (helicopter) | 7 | 0.29 M | 1.2 MB | 20.1 | 4.5 |
| MobileNetV2 | 92.0 ±1.4 | 92.0 | 62.5 (helicopter) | 2 | 3.59 M | 18.9 MB | 25.0 | 7.7 |
| CNN14 | 95.4 ±1.6 | 95.4 | 65.0 (helicopter) | 1 | 79.78 M | 323.5 MB | 74.5 | 9.8 |
| CLAP zero-shot | 90.3 ±0.7 | 89.8 | 32.5 (wind) | 6 | 28.19 M | 112.8 MB | 138.5 | 43.9 |
| CLAP + linear | 96.9 ±0.9 | 96.9 | 80.0 (helicopter) | 0 | 28.19 M | 112.8 MB | 138.5 | 43.9 |
| Ens CNN14+MNv2 | 94.8 ±0.9 | 94.8 | 60.0 (helicopter) | 1 | 83.36 M | 342.4 MB | 99.5* | 17.4* |
| Ens MNv2+CLAP | 97.4 ±0.9 | 97.3 | 77.5 (helicopter) | 0 | 31.78 M | 131.7 MB | 163.5* | 51.6* |

`*` Ensemble latency, params, and size are the sum of their components.
Latency is median batch 1 end-to-end, including file reading.
Hardware: Intel 16-thread CPU (fp32, 10 torch threads), RTX 4050 Laptop (fp16).

### KPI status

| Model | Acc ≥87% | Macro-F1 ≥85% | Min recall ≥75% | Latency ≤50 ms (CPU) | Latency ≤50 ms (GPU) | All 4 KPIs |
|---|---|---|---|---|---|---|
| MFCC+SVM | FAIL | FAIL | FAIL (15.0%) | PASS (7.5 ms) | n/a | FAIL |
| SmallCNN | FAIL (86.8%) | PASS | FAIL (52.5%) | PASS (15.9 ms) | PASS (3.5 ms) | FAIL |
| LightCNN | FAIL (85.8%) | PASS | FAIL (52.5%) | PASS (20.1 ms) | PASS (4.5 ms) | FAIL |
| MobileNetV2 | PASS (92.0%) | PASS (92.0%) | FAIL (62.5%) | PASS (25.0 ms) | PASS (7.7 ms) | 3 of 4 (CPU) |
| CNN14 | PASS (95.4%) | PASS (95.4%) | FAIL (65.0%) | FAIL (74.5 ms) | PASS (9.8 ms) | 3 of 4 (GPU) |
| CLAP zero-shot | PASS (90.3%) | PASS (89.8%) | FAIL (32.5%) | FAIL (138.5 ms) | PASS (43.9 ms) | FAIL |
| CLAP + linear | PASS (96.9%) | PASS (96.9%) | PASS (80.0%) | FAIL (138.5 ms) | PASS (43.9 ms, p95 about 55) | 3 of 4 (CPU); GPU borderline |
| Ens MNv2+CLAP | PASS (97.4%) | PASS (97.3%) | PASS (77.5%) | FAIL (163.5 ms) | FAIL (51.6 ms) | FAIL |

**Key conclusion on KPIs:** No single model meets all four KPIs on
CPU. MobileNetV2 meets three of the four (accuracy, F1, latency)
but fails the per-class KPI: helicopter recall is 62.5% (25/40,
five clips short of the 30/40 needed) and a second class is also
below 75%. CLAP + linear meets the three quality KPIs, including
every class at or above 75%, but its CPU latency (138.5 ms) is
about 2.8x the 50 ms limit. On the GPU its median is 43.9 ms
(pass), but its p95 is about 55 ms, so it is borderline.

## 5. Generative component

**Goal.** Test whether generated audio can help the classes that
the classifiers handle worst (helicopter, washing_machine, wind,
engine, airplane). The KPIs must be met by the classifier alone,
so the generator is an add-on that we evaluate honestly. **Short
answer: it did not help in a measurable way.**

### 5.1 Attempt 1: our own conditional VAE (negative result)

We trained a conditional VAE on log-mel spectrograms. The first
version produced NaN losses. The second version trained, but its
samples were blurry vertical stripes, not sound-like textures, at
all three KL weights we tried (beta 0.25, 2 and 8). Reconstruction
MSE was misleading as a quality measure. Likely causes, not
tested: only 40 clips per class, and a single global latent vector
cannot describe a steady texture such as wind or an engine. We
stopped here and kept it as a documented negative result (code in
src/gen/cvae.py, figures in figures/gen_cvae*.png).

### 5.2 Attempt 2: pretrained AudioLDM + CLAP filter

- **Generator:** `cvssp/audioldm-s-full-v2` through the diffusers
  library, 30 denoising steps, 16 kHz output. About 1.9 to 2.6 s
  per 5 s clip on the RTX 4050, peak GPU memory about 0.9 GB.
- **Prompts:** 4 text prompts for each of the 5 weak classes, 48
  clips per class (240 in total). We did no prompt tuning.
- **Quality filter:** CLAP zero-shot over the 50 class names. A
  generated clip is kept if the top-1 class is the intended class
  and its probability is at least 0.5.

Result of the filter, with the pass rate of real ESC-50 clips of
the same class as a reference:

| Class | Generated clips kept (of 48) | Real clips that pass |
|---|---|---|
| helicopter | 43 | 70% |
| engine | 20 | 80% |
| wind | 9 | 32% |
| washing_machine | 0 | 60% |
| airplane | 0 | 90% |

In total 72 of 240 clips were kept. We listened to samples: the
washing-machine clips sounded like noisy drums and the airplane
clips like a distant explosion, which agrees with the filter. For
wind the filter is itself weak (only 32% of real wind clips pass),
so the low kept rate is partly a filter limit and not only a
generator limit.

**Caveats about the filter.** (1) In the demo, one washing-machine
prompt produced a clip that sounded like door knocking. CLAP gave
it "helicopter" with 99%, while our MobileNetV2 said door knock.
This is a single clip, but it suggests that CLAP may accept any
regular thumping as helicopter, so some of the 43 kept helicopter
clips may not be real helicopters. We did not test this. (2) We
did not check whether the generator and the filter share CLAP-
family components, which would make the filter partly circular.
(3) We did not compute FAD, so generator quality is judged only by
the filter, listening and the downstream test below.

### 5.3 Downstream ablation: does synthetic data help?

We trained MobileNetV2 with the same recipe as the main model and
added synthetic clips to the training data of each fold. The
official folds and real test clips are unchanged. Three settings:
real data only, real + kept (72 clips), real + all (240 clips). We
used 3 seeds (0, 1, 2) for the first two settings and seed 0 only
for "all". One clip is 2.5 points of recall, so we judged the
result across seeds and not from a single run.

| Setting | Accuracy % (per seed) | Helicopter recall % (per seed) | Helicopter mean | Min recall % (per seed) | Classes <75% (per seed) |
|---|---|---|---|---|---|
| real only | 92.05 / 92.50 / 92.05 | 62.5 / 65.0 / 65.0 | 64.2 | 62.5 / 65.0 / 65.0 | 2 / 2 / 3 |
| real + kept | 92.00 / 92.15 / 92.25 | 70.0 / 67.5 / 60.0 | 65.8 | 70.0 / 67.5 / 60.0 | 3 / 2 / 1 |
| real + all (seed 0 only) | 92.35 | 75.0 | 75.0 | 70.0 | 1 |

Other weak classes (recall %, per seed):

| Class | real only | mean | real + kept | mean |
|---|---|---|---|---|
| washing_machine | 70.0 / 72.5 / 67.5 | 70.0 | 72.5 / 72.5 / 75.0 | 73.3 |
| wind | 75.0 / 75.0 / 70.0 | 73.3 | 70.0 / 75.0 / 80.0 | 75.0 |

![Synthetic data ablation](../figures/synth_ablation.png)

**Reading the result.**

- Accuracy did not change (92.0 to 92.5% in every run).
- Helicopter recall rose by 1.7 points on average (about two
  thirds of one clip). The spread across seeds is much larger:
  with synthetic data the three seeds gave 60.0, 67.5 and 70.0.
- Washing machine rose by 3.3 points with zero synthetic washing-
  machine clips in the data. This is a free measurement of seed
  noise, and it is bigger than the helicopter effect.
- The per-class KPI failed in all 7 runs, including the "all" run.
- The "all" run reached 75.0% on helicopter, but our rule asked
  for at least 67.5% in all three seeds, and we ran only one. So
  this is not established.

**Verdict: no clear effect.** The comparison also has a design
weakness: "kept" and "all" contain almost the same helicopter data
(43 vs 48 clips), so comparing them says little about the value of
filtering.

### 5.4 What we conclude about the generator

Text-to-audio models can produce plausible helicopter and some
engine and wind sounds, but not washing machine or airplane, and
the filter that decides what is usable is itself unreliable.
Adding the usable clips did not measurably improve the weak
classes. The generator therefore plays no part in meeting the
KPIs. Limits of this study: 3 seeds, one prompt set, no prompt
tuning, no FAD.

## 6. Per-class KPI attempt (mixup) and two more ablations

The deployable model (MobileNetV2) fails the per-class KPI on a
few classes. After the generator did not help, we tried one cheap
training change: mixup (blending pairs of training clips and their
labels), strength 0.4, run as `--mixup 0.4 --name mnv2_mixup04`.
Everything else in the recipe is unchanged. It is a single run
(one seed), compared with the three real-only seeds from Section
5.3.

| Setting | Accuracy % | Macro-F1 % | Min recall % | Classes <75% |
|---|---|---|---|---|
| real only (3 seeds) | 92.05 / 92.50 / 92.05 | 92.0 (seed 0 only) | 62.5 / 65.0 / 65.0 | 2 / 2 / 3 |
| mixup 0.4 (1 seed) | 90.85 | 90.83 | 67.5 | 3 |

Per-fold accuracy with mixup: 91.25, 91.00, 90.00, 93.25, 88.75.
Weakest classes with mixup (recall %): helicopter 67.5,
washing_machine 67.5, wind 70.0, mouse_click 77.5, fireworks 80.0.

**Reading the result.**

- Accuracy fell by 1.2 to 1.65 points compared with the three
  real-only runs. This is probably a real cost, though it comes
  from one run.
- Helicopter recall is 67.5%, 1 to 2 clips above the real-only
  runs (62.5 to 65.0). The seed spread we saw in Section 5.3 is
  about 10 points, so this is within noise.
- Washing machine (67.5) and wind (70.0) are not better than their
  real-only means (70.0 and 73.3).
- Three classes are still below 75%, so the per-class KPI still
  fails.

**Verdict: no help.** We stopped the KPI attempts here. Knowledge
distillation from CLAP + linear into MobileNetV2 is a possible
next step, but we did not try it. It needs a separate teacher per
fold, because a teacher that saw the test fold would leak labels,
and we expect a gain of only a few clips on helicopter.

### Two more ablations: augmentation and frozen backbone

The brief also asks for an augmentation ablation and a frozen-
versus-fine-tuned ablation. We ran both on MobileNetV2 with the same
official 5 folds and the same recipe as the main run (30 epochs,
batch size 32, learning rate 5e-4 for the backbone and 5e-3 for the
head, seed 0), changing one thing at a time. Evaluation is after the
last epoch only.

`--no_aug` switches off both the waveform augmentation (circular
time shift and random gain of +/- 6 dB) and SpecAugment. `--freeze`
trains only the final 50-class layer (`fc_audioset`). Everything
else is frozen, including `fc1` and the input batch norm. Batch-norm
layers stay in eval mode, while dropout and SpecAugment stay on.

| Run (MobileNetV2, 1 seed) | Acc % | Macro-F1 % | Worst class (recall %) | Classes <75% |
|---|---|---|---|---|
| Fine-tuned, with augmentation (main) | 92.05 +/- 1.4 | 92.0 | 62.5 (helicopter) | 2 |
| Fine-tuned, no augmentation | 91.95 +/- 1.8 | 91.9 | 62.5 (helicopter) | 2 |
| Frozen backbone, head only | 87.5 +/- 1.8 | 87.35 | 47.5 (helicopter) | 4 |

Per-fold accuracy without augmentation: 91.75, 93.00, 90.00, 94.75,
90.25. Per-fold accuracy with a frozen backbone: 90.25, 87.75,
86.50, 88.25, 84.75.

**Augmentation: no measurable effect.** Accuracy differs by 0.10
points (92.05% with augmentation, 91.95% without), which is 2 clips
out of 2000. That is smaller than the variation between seeds for
the same recipe in Section 5.3 (92.05 to 92.50). The weak classes
are the same. A possible reason is that other regularisation is
still on (pretrained weights, dropout 0.5, label smoothing 0.1,
weight decay), but we did not test that. With one seed we cannot say
that augmentation never helps, only that switching it off did not
hurt here.

**Frozen backbone: clearly worse.** Accuracy drops by 4.5 points
(about 90 clips) to 87.5%, and macro-F1 drops to 87.35%. The per-
class result also gets worse: helicopter 47.5%, washing machine
57.5%, water drops 67.5%, laughing 70.0%, so 4 classes are below
75%. The drop is larger than the fold-to-fold spread (about 1.8
points), but it is still one seed. The frozen model passes the
accuracy KPI by only 0.5 points. Its training loss stayed near 1.5,
while the no-augmentation fine-tuned run reached about 0.83, which
suggests that the head alone underfits. We did not verify this
further. The advantage of freezing is cost: about 186 s per fold
instead of about 245 s, and peak GPU memory of 270 MB instead of
about 1144 MB.

**Limitations.** One seed per run. The frozen run reuses the
learning rates of the main recipe and was not tuned, so a tuned
frozen run might do somewhat better. "Frozen" means everything
except the last layer. We did not use these two runs to choose any
setting. Neither changes the KPI verdict: MobileNetV2 still fails
the per-class KPI in both runs.

## 7. Live demo

The demo is a Gradio app (`python -m src.demo_app`) with two tabs.

- **Recognize:** upload an audio file (WAV and MP3 tested). The
  clip is read, resampled to 32 kHz and padded or trimmed to 5 s.
  The model shows its top 5 classes with probabilities, and a line
  with the processing time of that clip.
- **Generate:** type a text prompt, choose the number of steps and
  a seed. AudioLDM generates a clip (about 2 s on our GPU). CLAP
  zero-shot and our MobileNetV2 each show their top 5 for the
  generated clip, side by side.

The demo model is MobileNetV2 trained on all 2000 clips with the
same recipe (30 epochs, 316 s of training). Because it used every
clip, it has no held-out test set. Its honest performance estimate
is the 5-fold result in Section 4, not anything measured in the
demo. The time shown in the Recognize tab includes file reading
and runs on the GPU, so it is not the CPU benchmark of Section 4.

**Demo timing.** We timed the demo's own file-loading function plus
the saved model outside the browser, with `python -m src.time_demo`:
10 warm-up runs, then 100 timed runs over 20 ESC-50 WAV clips (5 s
each), on the RTX 4050 with fp16.

| Part of the demo path | Median ms | p95 ms | Max ms |
|---|---|---|---|
| File read + resample | 3.1 to 3.4 | n/a | n/a |
| Total (read + resample + model) | 9.6 to 11.1 | 15.2 to 19.4 | 16.5 to 25.5 |

All 100 runs in both runs were well under 50 ms. The time varies a
little from run to run on the same machine: two runs gave a total
median of 9.6 and 11.1 ms, and the slowest single run was 16.5 and
25.5 ms. The total is close to the 7.7 ms GPU model time in Section
4 plus the file loading. This excludes the browser, and the clips
are probably in the Windows file cache after the warm-up. Single
readings shown in the browser were different: 35 ms and 55 ms for
two 5 s clips, and about 800 ms for MP3 files of 26 s and 36 s. We
did not find out why the browser readings differ, so we treat them
as single observations and not as a benchmark. Long files probably
take longer to decode and resample, but we did not test that.

As a pipeline check, the same loading code and the demo model
predicted the correct class for 6 of 6 ESC-50 clips (3 dog, 3
footsteps). The demo model was trained on these clips, so this shows
that the loading and model code work, not that the model is
accurate.

**What we saw.** A generated helicopter clip: CLAP said helicopter
(100%), MobileNetV2 said helicopter (52%). A generated washing-
machine clip: CLAP said helicopter (99%), MobileNetV2 said door
knock (34%), and the clip sounded like knocking. These are single
examples. Recording from the microphone in the browser is
untested.

## 8. Limitations and caveats

**About the results.**

- Per-class recall is a noisy target: 40 clips per class means one
  clip is 2.5 points, and helicopter moved by about 10 points
  between seeds.
- The synthetic-data ablation has only 3 seeds, one prompt set and
  no prompt tuning, and the "all" setting was run once. Mixup was
  run once.
- The ensemble was chosen as the best of about 25 combinations
  using the test folds, so its numbers are optimistic. Zero-shot
  CLAP hurt every ensemble it was in.
- The demo model has no held-out test set.

**About pretrained models (partly checked).** MobileNetV2 and
CNN14 are pretrained on AudioSet. We did not check how much
AudioSet overlaps with ESC-50 clips. For CLAP, the Hugging Face
model card names LAION-Audio-630K (633,526 audio-text pairs) as
the dataset of the paper and uses ESC-50 in its zero-shot example,
but it does not list the data sources or say whether ESC-50 clips
were excluded from training. We did not read the paper's data
section. So overlap with ESC-50 cannot be ruled out, and if it
exists the pretrained models' scores, and especially the CLAP
zero-shot score, could be optimistic. The 5-fold protocol itself
has no leakage between our own training and test folds.

Source: [CLAP model card](https://huggingface.co/laion/clap-htsat-unfused).

**About the generator.** The CLAP filter may accept any regular
thumping as helicopter (untested). We did not check whether
AudioLDM and CLAP share components, which would make the filter
partly circular. AudioLDM outputs 16 kHz audio, while ESC-50 is
used at 32 kHz here, so a classifier could learn the bandwidth
difference as a shortcut. We did not compute FAD.

**About latency.**

- One machine only: Intel 16-thread CPU (10 torch threads) and RTX
  4050 Laptop, Windows 11, torch 2.6.0+cu124.
- The CPU runs use fp32, the GPU runs use fp16.
- Models were timed with random weights on the same 50 files,
  cycled. CNN14 and CLAP used fewer runs.
- Timings vary between sessions: CNN14 on CPU measured 94.9, 93.3,
  71.2 and 74.5 ms, so the numbers are best read as ranges. We did
  not repeat every model in every session, so small differences
  between models should be treated as noise.
- Ensemble latency is the sum of its parts, not measured.
- The CLAP + linear GPU median of 43.9 ms passes, but its p95 is
  about 55 ms.

## 9. Conclusion

**What works.** Fine-tuned pretrained audio networks are far
better than models built from scratch on 2000 clips: MFCC + SVM
reaches 56.4%, our from-scratch CNNs 85.8 to 86.8%, MobileNetV2
92.0%, CNN14 95.4% and CLAP + linear probe 96.9% (5-fold cross-
validation, official folds).

**KPI outcome.** Accuracy and macro-F1 are met by MobileNetV2,
CNN14, CLAP and the ensembles. The 50 ms limit on CPU is met by
MobileNetV2 (25.0 ms) and by the smaller models, not by CNN14
(74.5 ms) or CLAP (138.5 ms). The per-class recall of at least 75%
is met by only one single model, CLAP + linear (worst class
80.0%), and by the MobileNetV2 + CLAP ensemble. **No model meets
all four KPIs on CPU.** CLAP + linear meets all four by median on
the GPU (43.9 ms), but its p95 is about 55 ms.

**Recommended models.** For deployment under the latency limit:
MobileNetV2 (92.0% accuracy, 25.0 ms on CPU), with the known
weakness that helicopter (62.5%) and one more class are below 75%.
For best quality when 140 ms on CPU is acceptable: CLAP + linear
probe.

**Generative component.** Our own cVAE failed. AudioLDM with a
CLAP filter produced usable helicopter clips and some engine and
wind clips, but nothing usable for washing machine or airplane.
Adding the clips to training had no clear effect, and mixup did
not help either. The generator is part of the demo and is reported
as a negative result, and it plays no part in the KPI numbers.

Two more ablations (Section 6) show that switching off augmentation
made no measurable difference (91.95% versus 92.05%), while freezing
the backbone cost about 4.5 points (87.5%) and made helicopter and
washing machine much worse. All of these are single-seed results.

**What we did not do.**

- AST (optional model) and FAD for the generator.
- Distillation from CLAP + linear into MobileNetV2, the most
  promising next step for the per-class KPI.
- More seeds for the synthetic-data, mixup and ablation
  experiments, and a tuned learning rate for the frozen run.
- A check of pretraining overlap with ESC-50 (Section 8).

## 10. Reproduce

Setup: Python 3.12, a virtual environment, `pip install -r
requirements.txt`, and PyTorch with CUDA from the PyTorch wheel
index. Clone ESC-50 into `data/ESC-50`. Download the PANNs
checkpoints into `checkpoints/` (links in README.md). Run all
commands from the repository root.

```
python -m src.data.cache_audio
python -m src.models.mfcc_svm
python -m src.models.cnn_small
python -m src.models.cnn_light
python -m src.models.cnn14
python -m src.models.mobilenetv2
python -m src.models.clap_probe
python -m src.ensemble
python -m src.benchmark_latency
python -m src.benchmark_clap
python -m src.compare_models
python -m src.analyze_errors
python -m src.weak_report
python -m src.gen.cvae
python -m src.gen.make_synth
python -m src.models.mobilenetv2 --synth kept --name mnv2_synth_kept
python -m src.models.mobilenetv2 --synth all --name mnv2_synth_all
python -m src.synth_ablation
python -m src.models.mobilenetv2 --mixup 0.4 --name mnv2_mixup04
python -m src.models.mobilenetv2 --no_aug --name mnv2_noaug
python -m src.models.mobilenetv2 --freeze --name mnv2_frozen
python -m src.train_final
python -m src.time_demo
python -m src.demo_app
```

Notes. Run the model scripts before `src.ensemble` and
`src.compare_models`, which read their saved results. The
synthetic-data ablation needs `src.gen.make_synth` first. Use
`--seed 1` and `--seed 2` for the extra seeds. Training time per
fold on our GPU is about 245 s for MobileNetV2 and 577 s for
CNN14. The `--quick` flag runs one fold for two epochs as a smoke
test and saves nothing. `src.make_table` only writes
results/results_table.md; it edits the README only if the README
contains the RESULTS:START and RESULTS:END markers, which it does
not.
The order above was written from the scripts' arguments. We did not
re-run the whole chain from scratch on a clean machine.

