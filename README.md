# AI Form Coach

Video-based classification of **correct vs. wrong exercise form** from MediaPipe 3D pose keypoints.

## Classes (10)

| Exercise | Correct | Wrong |
|---|---|---|
| Squat | hips below knees, knees over toes | knees cave in |
| Deadlift | neutral spine, bar close | rounded lower back |
| Overhead press | ribs down, body straight | lower back over-arched |
| Push-up | head–hips–ankles in one line | hips sag |
| Bulgarian split squat | torso upright, front knee tracks over toes | front knee caves in |

## Data

- Training: public YouTube form videos (only keypoints, video IDs and time ranges are stored).
- Test: own recordings (unseen people and places).
- Raw videos are **not** included in this repository.

```
data/
  raw_keypoints/<class>/*.npy   # training keypoints (T, 33, 3)
  test_keypoints/<class>/*.npy  # test keypoints
```

## Setup

- Python 3.10

```bash
pip install -r requirements.txt
```

## Run

```bash
python scripts/p1_create_raw_keypoints.py   # video -> keypoints
python scripts/p1_2_post_processing.py      # cleaning / smoothing
python scripts/p2_create_dataset.py         # sliding windows (30 frames, stride 15)
python scripts/p3_train_mlp.py              # train baseline MLP -> checkpoints/best_mlp.pth
python scripts/p4_predict.py                # predict on unseen videos
```

## Results

Work in progress. Accuracy and confusion matrix will be saved in `results/`.
