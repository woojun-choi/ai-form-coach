# AI Form Coach

Classifies **which exercise** a person is doing **and whether the form is correct or a typical mistake**, from MediaPipe 3D pose keypoints.

## Classes (10)

| Exercise | Correct (`*_correct`) | Mistake | Best view |
|---|---|---|---|
| Squat | hips to knee height, knees over toes | `squat_kneecave`: knees collapse inward | front |
| Deadlift | neutral spine, bar close | `deadlift_roundback`: back rounds | side |
| Overhead press (standing) | ribs down, body straight | `ohp_archback`: lower back over-arches | side |
| Push-up | head-hips-ankles in one line | `pushup_hipsag`: hips sag | side |
| Bulgarian split squat | torso upright, front knee over toes | `bss_wrong`: front knee caves in, or stance so short that the front knee shoots far past the toes | front / side |

## Data

| | Source | Unit of independence |
|---|---|---|
| Training / validation | public YouTube form videos, labeled by time range in [`data/segments.csv`](data/segments.csv) | YouTube channel |
| Test | own recordings, never used for training or validation; labeled by time range in [`data/test_segments.csv`](data/test_segments.csv) before the model was run on them (one label was corrected afterwards, see [Test](#test)). Two classes that could not be recorded are covered by two public videos from channels that are not in the training data, scored separately | person / place; YouTube channel |

- 72 videos from 66 channels, 157 labeled segments, 26.9 min. Every source video with its channel and link is listed in [`data/SOURCES.md`](data/SOURCES.md).
- Mistake demonstrations are rare on YouTube, so the mistake classes are much smaller than the correct classes (see table); every mistake class has at least 5 source videos. Side-by-side "wrong vs right" videos are used by keeping one panel (`crop` column in `segments.csv`).
- Videos are **not** in this repository (copyright / privacy). The repository contains the keypoints (`data/raw_keypoints`, `data/test_keypoints`), the labels, the code and the trained models.

| Class | Videos | Segments | Seconds | 1 s windows |
|---|---|---|---|---|
| `bss_correct` | 26 | 46 | 588 | 1113 |
| `bss_wrong` | 6 | 6 | 30 | 52 |
| `deadlift_correct` | 11 | 16 | 227 | 435 |
| `deadlift_roundback` | 6 | 9 | 78 | 144 |
| `ohp_archback` | 5 | 9 | 58 | 105 |
| `ohp_correct` | 9 | 14 | 132 | 244 |
| `pushup_correct` | 7 | 20 | 237 | 447 |
| `pushup_hipsag` | 6 | 6 | 34 | 61 |
| `squat_correct` | 11 | 23 | 180 | 326 |
| `squat_kneecave` | 7 | 8 | 49 | 88 |

## Setup

- Python 3.10

```bash
pip install -r requirements.txt
```

## Run

Everything from step 2 on works from the keypoints already in the repository.

```bash
python scripts/p0_download_videos.py        # (optional) re-download the YouTube sources in data/segments.csv
python scripts/p1_create_raw_keypoints.py   # (optional) videos -> MediaPipe keypoints (needs the videos)
python scripts/p1_2_post_processing.py      # gap filling, resampling to 30 fps, smoothing
python scripts/p2_create_dataset.py         # 1 s windows (30 frames, stride 15), channel-grouped 5 folds
python scripts/p3_train_mlp.py              # baseline MLP -> checkpoints/best_mlp.pth, results/baseline/
python scripts/p3_2_experiments.py --all    # experiments E0-E7 (+ side branches), 5 folds x 3 seeds -> results/experiments.csv
python scripts/p3_2_experiments.py --final E7   # train the chosen model on all training data
python scripts/p4_predict.py                # evaluate final model and baseline on the test videos -> results/test/
```

All seeds are fixed, so the experiments give the same numbers again on the same computer. The scripts use 8 CPU threads; another number of threads (or another CPU) rounds differently and shifts the scores a little. With 2 threads E7 gave macro-F1 0.622 and mistake F1 0.440 instead of 0.610 and 0.408, so differences of about 0.03 in mistake F1 should not be over-read.

### Demo

```bash
python scripts/p4_predict.py --render                  # overlay video for every test video -> results/demo/
python scripts/p4_predict.py --video path/to/clip.mp4  # predict any new video
```

The overlay shows the skeleton, the predicted class with its confidence at every moment, the top-6 class probabilities and (for test videos) the true class. Colors on test videos: green = right class, yellow = a mistake is seen but of the wrong kind, red = wrong.

## Method

- **Pre-processing**: missing frames interpolated, resampled to 30 fps, Savitzky-Golay smoothing; clips with > 30 % missing frames are dropped.
- **Samples**: 1 s windows (30 frames, stride 15) for the baseline; the final model uses 3 s windows (90 frames = three back-to-back 1 s windows, stride 15), which leaves out 4 of the 157 clips because they are shorter than 3 s (two `pushup_hipsag`, one `squat_kneecave`, one `squat_correct`). A clip's prediction is the mean of its window probabilities.
- **Validation**: 5 folds split by YouTube channel, so the validation person / place is never in training; each experiment is repeated with 3 seeds (15 runs). Folds are balanced on each class's share so that the few mistake channels are spread over different folds.
- **Features**: `raw` (99 coordinates), `norm` (hip-centred, torso-length scaled, rotated to face one direction), `angles` (16 coach measures: knee / hip / elbow / shoulder angles, body line, trunk lean, knee-to-ankle width ratio, ...).
- **Synthetic mistakes** (training folds only, `features.synthesize_mistake`): a correct window is turned into its exercise's mistake by moving the joints that define it - knees pulled toward the midline in proportion to knee bend (squat, front leg of the split squat), hips lowered (push-up), upper body rotated backward about the hips (overhead press) or curled toward the chest about the mid-trunk (deadlift). Validation and test always use real videos only.

## Results

### Cross-validation (unseen channels, mean ± std over 5 folds x 3 seeds)

The main line (E0 → E7) changes **one thing at a time**, each time because of a problem seen in the previous result. Experiments ending in `b` are side branches that test an alternative or check a choice; the main line continues from the better option.

The project's goal is to tell a mistake apart from correct form, so besides macro-F1 (10 classes) the table reports **mistake F1** (macro-F1 over the 5 mistake classes, per fold). Window accuracy is dominated by the large correct classes.

| Exp | Builds on | Problem seen (diagnosis) | Change | Window acc | Macro-F1 | Mistake F1 | Clip acc | Exercise acc |
|---|---|---|---|---|---|---|---|---|
| E0 | - | starting point | baseline MLP on raw keypoints, 1 s windows | 0.738 ± 0.049 | 0.516 ± 0.066 | 0.291 ± 0.123 | 0.711 ± 0.066 | 0.909 ± 0.033 |
| E1 | E0 | the MLP flattens the 30 frames and cannot use the order of the movement | bidirectional GRU | 0.753 ± 0.035 | 0.521 ± 0.062 | 0.280 ± 0.141 | 0.732 ± 0.050 | 0.925 ± 0.015 |
| E1b | E0 | which temporal model? | dilated 1D-CNN (TCN) | 0.760 ± 0.042 | 0.521 ± 0.077 | 0.273 ± 0.163 | 0.739 ± 0.061 | 0.924 ± 0.037 |
| E2 | E1 | errors are correct-vs-mistake confusions; raw coordinates change with body size and camera direction, a mistake is defined by joint angles | normalised coordinates + 16 angle features | 0.768 ± 0.069 | 0.523 ± 0.091 | 0.298 ± 0.145 | 0.753 ± 0.085 | 0.929 ± 0.033 |
| E2b | E2 | are the coordinates still needed? | angle features only | 0.747 ± 0.066 | 0.515 ± 0.085 | 0.301 ± 0.099 | 0.750 ± 0.059 | 0.929 ± 0.025 |
| E3 | E2 | mistake classes have 2-21x fewer windows, so the model rarely predicts a mistake | class-balanced loss | 0.739 ± 0.046 | 0.512 ± 0.058 | 0.306 ± 0.133 | 0.742 ± 0.074 | 0.929 ± 0.034 |
| E4 | E3 | each mistake video shows one fixed side (front leg, side facing the camera) | left/right mirror augmentation | 0.765 ± 0.069 | 0.548 ± 0.096 | 0.335 ± 0.139 | 0.764 ± 0.088 | 0.947 ± 0.027 |
| E5 | E4 | a mistake shows only at one moment of a 2-3 s repetition; many 1 s windows of a mistake clip contain no mistake | 2 s windows | 0.800 ± 0.070 | 0.572 ± 0.111 | 0.341 ± 0.179 | **0.802 ± 0.077** | 0.963 ± 0.027 |
| E6 | E5 | slow repetitions (split squat, deadlift) take about 3 s | 3 s windows | **0.841 ± 0.059** | **0.610 ± 0.091** | 0.369 ± 0.160 | 0.800 ± 0.085 | 0.979 ± 0.025 |
| **E7** | E6 | mistakes come from only 5-7 videos, correct form from 60+ people | synthetic mistakes from correct reps (training folds only) | 0.742 ± 0.075 | **0.610 ± 0.071** | **0.408 ± 0.108** | 0.784 ± 0.061 | 0.972 ± 0.023 |
| E7b | E7 | remaining errors are inside an exercise | two-stage: exercise, then correct-vs-mistake | 0.752 ± 0.070 | 0.587 ± 0.061 | 0.394 ± 0.129 | 0.749 ± 0.055 | **0.986 ± 0.015** |

![experiments](results/experiments.png)

Per-class F1 of the mistake classes along the main line:

![mistake F1](results/mistake_f1.png)

| | E0 | E2 | E4 | E5 | E6 | E7 |
|---|---|---|---|---|---|---|
| `squat_kneecave` | 0.58 | 0.47 | 0.64 | 0.53 | 0.56 | **0.66** |
| `pushup_hipsag` | 0.43 | 0.48 | 0.43 | **0.51** | 0.50 | **0.51** |
| `ohp_archback` | 0.33 | 0.38 | 0.33 | 0.41 | 0.41 | **0.50** |
| `deadlift_roundback` | 0.37 | 0.41 | 0.39 | 0.40 | **0.44** | 0.34 |
| `bss_wrong` | 0.00 | 0.02 | 0.08 | **0.13** | 0.09 | 0.11 |

(F1 over all 15 runs pooled. Per-experiment confusion matrices: `results/experiments/<exp>/confusion_matrix.png`.)

**Window lengths on the same footing.** Longer windows also change *what is scored*: 3 s windows leave out 4 short clips and the ends of the others, so the scores above are not from the same samples. Here every model is scored on the same 3 s stretches of video; for the 1 s and 2 s models the probabilities of the windows inside a stretch are averaged (`results/same_segments.csv`).

| Same 3 s stretches | E0 | E4 (1 s) | E5 (2 s) | E6 (3 s) | E7 (3 s + synthetic) |
|---|---|---|---|---|---|
| Macro-F1 | 0.518 ± 0.088 | 0.587 ± 0.123 | 0.591 ± 0.116 | **0.614 ± 0.088** | 0.610 ± 0.071 |
| Mistake F1 | 0.260 ± 0.146 | 0.361 ± 0.180 | 0.348 ± 0.191 | 0.369 ± 0.160 | **0.408 ± 0.108** |

**Findings**

- **The exercise is easy, the mistake is hard.** Exercise accuracy is 91-99 % in every experiment; almost all errors are correct-vs-mistake confusions *inside* an exercise (blocks on the diagonal of the confusion matrices).
- **Model (E1, E1b)**: GRU and TCN are both only slightly better than the MLP on 1 s windows (macro-F1 0.521 vs 0.516). With 30 frames there is little order to exploit; the GRU was kept because it is smaller and more stable across folds (std 0.062 vs 0.077).
- **Features (E2, E2b)**: normalised coordinates + angles help a little (0.523); angles alone are about as good for the mistakes (0.301) but worse for the exercise and the correct classes, so both are kept.
- **Imbalance (E3, E4)**: the class-balanced loss alone did not help; together with mirror augmentation (more varied mistake examples) the mistake F1 rose to 0.335 and exercise accuracy to 0.947.
- **Window length (E5, E6)** looks like the largest gain in the first table (macro-F1 0.548 → 0.572 → 0.610), but more than half of it comes from scoring different samples. On the same 3 s stretches it is small: macro-F1 +0.027 (better in 9 of 15 runs) and mistake F1 +0.008 (8 of 15) from E4 to E6. The 3 s window was kept because it is not worse and varies less over the folds.
- **What raised the mistake F1 on the same stretches**: model, input, class balance and mirroring together (E0 → E4, +0.101) and synthetic mistakes (E6 → E7, +0.039). From the baseline to E7 it rises by +0.148 (13 of 15 runs).
- **Synthetic mistakes (E7)**: the mistake F1 rises from 0.369 to 0.408 (`ohp_archback` 0.41 → 0.50, `squat_kneecave` 0.56 → 0.66) at the same macro-F1 and with a smaller spread over folds (± 0.071 vs ± 0.091). The cost: more correct reps are flagged as mistakes (window accuracy 0.841 → 0.742, `bss_correct` F1 0.96 → 0.84), and `deadlift_roundback` gets worse (0.44 → 0.34): the synthetic rounding (curling the upper body) does not look like real rounding.
- **Two-stage (E7b)** recognises the exercise best (0.986) but does not separate the mistakes better.
- **Still weak**: `bss_wrong` (30 s from 6 videos; F1 ≈ 0.1) and `deadlift_roundback` (MediaPipe has no spine points, so rounding is only visible through shoulder / head positions).

**Final model: E7** - chosen because the goal is to catch mistakes: the highest mistake F1 at the best macro-F1. Bidirectional GRU (hidden 64, mean + max pooling over time), input (90 frames, 115 features = 99 normalised coordinates + 16 angles), Adam lr 1e-3, batch 64, 30 epochs, class-balanced cross-entropy, mirror augmentation, synthetic mistakes (0.5 per correct window). If false alarms matter more than missed mistakes, E6 is the alternative.

### Test

Five phone recordings of the author (one person, not in any training video), filmed separately on Dec 10, 11 and 16 (training uses YouTube videos only), in three places that look nothing like the training videos (a school lobby, a lounge, a small room at home), with no gym equipment (a bag instead of a bar, no weight for the press). They were cut into **12 labeled segments of 8 classes** in [`data/test_segments.csv`](data/test_segments.csv); the labels were committed before either model was run on them. Left out: a side-view squat (knee cave cannot be seen from the side).

**Two classes could not be recorded** (`bss_wrong`, `pushup_hipsag`), so one public mistake demonstration was added for each (`source` = `youtube`). Both come from channels that are not among the 66 training channels, so neither the person nor the place was seen in training. They were labeled and committed before either model was run on them, and they are **not** mixed into the scores of the own recordings. In the push-up video a coach kneels next to the exercising person; the tracked skeleton was checked to be the exercising person in every frame.

**One label was corrected after the results were known.** A front-view press at home was first labeled `ohp_correct`. On review, the author who performed it judged the form wrong: the body tilts sideways and the arms go up one at a time. It is not an over-arched back either, so none of the 10 classes is its true label (`ohp_other`). It is left out of the 10-class scores and used only in the correct-vs-mistake check. With its first label the scores were 9 / 13 (baseline) and 8 / 13 (E7), window accuracy 0.683 and 0.612.

10-class scores, own recordings only:

| Model | Window acc | Video acc | Exercise acc (video) | Mistake class right |
|---|---|---|---|---|
| Baseline MLP | 0.664 | 8 / 12 (0.667) | **11 / 12** | 0 / 3 |
| Final E7 | 0.663 | 8 / 12 (0.667) | 10 / 12 | 0 / 3 |

Correct vs mistake only (is the form right, whatever the exercise and the kind of mistake), all 15 segments:

| Model | Mistakes flagged, own | Mistakes flagged, YouTube | Mistakes flagged, all | Correct form passed |
|---|---|---|---|---|
| Baseline MLP | 0 / 4 | 0 / 2 | 0 / 6 | 8 / 9 |
| Final E7 | **2 / 4** | **1 / 2** | **3 / 6** | 8 / 9 |

| Segment | True | E7 | Baseline |
|---|---|---|---|
| lobby squat, front | `squat_correct` | ✓ | ✓ |
| lobby squat, oblique | `squat_correct` | ✓ | ✓ |
| lobby press, front / side / oblique | `ohp_correct` | ✓ ✓ ✓ | ✓ ✓ `ohp_archback` |
| home press, side | `ohp_archback` | `ohp_correct` | `ohp_correct` |
| lobby deadlift, front / oblique | `deadlift_correct` | ✓ ✓ | ✓ ✓ |
| lobby deadlift, side | `deadlift_roundback` | `squat_correct` | `deadlift_correct` |
| home squat, front | `squat_kneecave` | `deadlift_roundback` | `bss_correct` |
| lounge split squat, side | `bss_correct` | `bss_wrong` | ✓ |
| lounge incline push-up | `pushup_correct` | ✓ | ✓ |
| YouTube push-up, side | `pushup_hipsag` | ✓ | `pushup_correct` |
| YouTube split squat, front | `bss_wrong` | `bss_correct` | `bss_correct` |
| home press, front | `ohp_other` (outside the 10 classes) | `squat_kneecave` | `ohp_correct` |

What the test shows (one person and 12 segments for the 10-class scores, so one segment = 8.3 points; the final model was **not** changed after seeing these results):

- **E7 flags half of the mistakes, the baseline none** - but only one of them for the right reason: the sagging push-up (all 14 windows, confidence 1.00). The other two (home squat, tilted press) are called a mistake of a different exercise; the tilted press as `squat_kneecave` is closer to luck than to understanding. The correct-vs-mistake check was added after the first results, and with 6 mistakes it is an indication, not proof.
- **The missed mistakes are the classes that were already weak in cross-validation**: rounded back (F1 0.34; spine shape is not visible in the keypoints), split squat knee (F1 below 0.15; the knee moves in only slightly in this video), over-arched press (37 % missed; the clip is also short, 4.7 s, 4 windows).
- **E7 raises false alarms on correct form**, the cost already seen in cross-validation (`bss_correct` F1 0.96 → 0.84): the correct split squat is called `bss_wrong`/`squat_kneecave` in most windows, while the baseline gets it right.
- **Movements that differ from the training videos are confused across exercises.** The deadlift with a bag goes down to the floor with the hips as low as in a squat → `squat_correct`; the knee-cave squat with the hands pushing the knees and the trunk folded forward → `deadlift_roundback`.
- The cross-validation ranking (E7 > baseline, clip accuracy 0.784 vs 0.711) did **not** carry over to the 10-class scores of this small, very different test set. A likely reason: E7 learned the YouTube way of moving more closely (3 s windows, synthetic knee cave), so it gains nothing on movements unlike the training videos.

Files: `results/test/test_metrics.json` (per-video predictions), `results/test/confusion_matrix_{final,baseline}.png`.
