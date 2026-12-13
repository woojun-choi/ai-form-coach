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
| Test | own recordings, never used for training or validation (`data/test_videos/<class>/front.mp4`, `side.mp4`) | - |

- 57 videos from 53 channels, 117 labeled segments, 21.5 min. Every source video with its channel and link is listed in [`data/SOURCES.md`](data/SOURCES.md).
- Mistake demonstrations are rare on YouTube, so the mistake classes are much smaller than the correct classes (see table). Side-by-side "wrong vs right" videos are used by keeping one panel (`crop` column in `segments.csv`).
- Videos are **not** in this repository (copyright / privacy). The repository contains the keypoints (`data/raw_keypoints`, `data/test_keypoints`), the labels, the code and the trained models.

| Class | Videos | Segments | Seconds | 1 s windows |
|---|---|---|---|---|
| `bss_correct` | 20 | 35 | 507 | 966 |
| `bss_wrong` | 3 | 3 | 13 | 23 |
| `deadlift_correct` | 10 | 13 | 183 | 351 |
| `deadlift_roundback` | 5 | 6 | 61 | 116 |
| `ohp_archback` | 4 | 6 | 42 | 76 |
| `ohp_correct` | 7 | 10 | 77 | 141 |
| `pushup_correct` | 5 | 17 | 208 | 395 |
| `pushup_hipsag` | 4 | 4 | 23 | 41 |
| `squat_correct` | 8 | 18 | 147 | 268 |
| `squat_kneecave` | 4 | 5 | 32 | 57 |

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
python scripts/p3_2_experiments.py --all    # experiments E0-E8, 5 folds x 3 seeds -> results/experiments.csv
python scripts/p3_2_experiments.py --final E5   # train the chosen model on all training data
python scripts/p4_predict.py                # evaluate final model and baseline on the test videos -> results/test/
```

### Demo

```bash
python scripts/p4_predict.py --render                  # overlay video for every test video -> results/demo/
python scripts/p4_predict.py --video path/to/clip.mp4  # predict any new video
```

The overlay shows the skeleton, the predicted class with its confidence at every moment, the top-6 class probabilities and (for test videos) the true class.

## Method

- **Pre-processing**: missing frames interpolated, resampled to 30 fps, Savitzky-Golay smoothing; clips with > 30 % missing frames are dropped.
- **Samples**: 1 s windows (30 frames, stride 15). A clip's prediction is the mean of its window probabilities.
- **Validation**: 5 folds split by YouTube channel, so the validation person / place is never in training; each experiment is repeated with 3 seeds (15 runs). Folds are balanced on each class's share so that the few mistake channels are spread over different folds.
- **Features**: `raw` (99 coordinates), `norm` (hip-centred, torso-length scaled, rotated to face one direction), `angles` (16 coach measures: knee / hip / elbow / shoulder angles, body line, trunk lean, knee-to-ankle width ratio, ...).

## Results

### Cross-validation (unseen channels, mean ± std over 5 folds x 3 seeds)

| Exp | Builds on | Change | Window acc | Macro-F1 | Clip acc | Exercise acc |
|---|---|---|---|---|---|---|
| E0 | - | baseline MLP on raw keypoints | 0.790 ± 0.067 | 0.500 ± 0.057 | 0.750 ± 0.076 | 0.929 ± 0.045 |
| E1 | E0 | body-centred normalised coordinates | 0.730 ± 0.076 | 0.414 ± 0.050 | 0.739 ± 0.065 | 0.909 ± 0.058 |
| E2 | E1 | + joint-angle / form features | 0.720 ± 0.052 | 0.425 ± 0.045 | 0.718 ± 0.045 | 0.922 ± 0.055 |
| E3 | E2 | GRU instead of MLP | 0.786 ± 0.079 | 0.478 ± 0.049 | 0.749 ± 0.068 | 0.935 ± 0.046 |
| E4 | E2 | TCN instead of MLP | 0.730 ± 0.061 | 0.436 ± 0.058 | 0.725 ± 0.035 | 0.915 ± 0.066 |
| **E5** | E3 | + mirror augmentation + class-balanced loss | 0.786 ± 0.068 | **0.513 ± 0.066** | **0.792 ± 0.041** | **0.959 ± 0.022** |
| E6 | E3 | angle features only | 0.784 ± 0.064 | 0.473 ± 0.045 | 0.775 ± 0.048 | 0.928 ± 0.027 |
| E7 | E5 | two-stage: exercise, then correct-vs-mistake | 0.777 ± 0.088 | 0.475 ± 0.086 | 0.767 ± 0.068 | 0.957 ± 0.019 |
| E8 | E7 | + time-warp / joint-jitter augmentation | 0.790 ± 0.088 | 0.488 ± 0.079 | 0.780 ± 0.080 | 0.960 ± 0.015 |

![experiments](results/experiments.png)

Per-experiment confusion matrices: `results/experiments/<exp>/confusion_matrix.png`.

**Findings**

- The exercise itself is recognised reliably (93-96 %); almost all errors are correct-vs-mistake confusions *inside* an exercise (red blocks in the confusion matrices).
- Window accuracy is dominated by the large correct classes; macro-F1 and the mistake classes are what separate the models.
- E5 (temporal GRU + mirror augmentation + class-balanced loss) is the best on macro-F1, clip accuracy and exercise accuracy, and it is the most stable across folds. `squat_kneecave` F1 rises from 0.31 (E0) to 0.61 (E5).
- Differences between most experiments are within one standard deviation; the limiting factor is the amount of mistake data, not the model.
- `bss_wrong` (3 videos, 23 windows) is never recognised in cross-validation - the clearest failure case.

**Final model: E5.**

### Test (own recordings)

Run `python scripts/p4_predict.py` after adding the test videos; results are written to `results/test/`.
