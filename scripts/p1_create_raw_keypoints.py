"""Extract MediaPipe BlazePose 3D world keypoints.

Training : every row of data/segments.csv (one labeled time range of a
           YouTube video) -> data/raw_keypoints/<class>/<video>_<start>-<end>[c<x0>-<x1>].npz
           Optional `crop` column "x0-x1" (fractions of the width) keeps one
           panel of a side-by-side "wrong vs right" video.
Test     : every row of data/test_segments.csv (one labeled time range of an
           own recording in data/test_videos/)
           -> data/test_keypoints/<class>/<video>_<start>-<end>.npz

Each .npz stores `data` with columns [frame, landmark, x, y, z, visibility]
(y flipped so that up is positive) and the source frame rate `fps`.

Usage:
    python scripts/p1_create_raw_keypoints.py            # train + test
    python scripts/p1_create_raw_keypoints.py --only test
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEGMENTS_CSV = ROOT / "data" / "segments.csv"
TEST_SEGMENTS_CSV = ROOT / "data" / "test_segments.csv"
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"

MAX_WIDTH = 960  # downscale large videos; pose accuracy is unchanged at this size


def extract_3d_keypoints(video_path, out_path, start=None, end=None, crop=None):
    """Run BlazePose on [start, end] seconds of a video (optionally only the
    horizontal band crop=(x0, x1) of the frame) and save the keypoints."""
    import mediapipe as mp

    if out_path.exists():
        return out_path.name, "exists"

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)

    rows = []
    frame_idx = 0
    n_detected = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if end is not None and t > end:
            break

        if crop is not None:
            w = frame.shape[1]
            frame = frame[:, int(crop[0] * w):int(crop[1] * w)]
        h, w = frame.shape[:2]
        if w > MAX_WIDTH:
            frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.pose_world_landmarks:
            n_detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        frame_idx += 1

    cap.release()
    pose.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, data=np.asarray(rows, dtype=np.float64), fps=fps)
    return out_path.name, f"{n_detected}/{frame_idx} frames detected"


def parse_crop(text):
    if not text:
        return None
    x0, x1 = (float(v) for v in text.split("-"))
    return x0, x1


def segment_name(row):
    """<video>_<start>-<end>, plus c<x0>-<x1> for a cropped panel."""
    name = f"{row['video_id']}_{float(row['start_s']):g}-{float(row['end_s']):g}"
    if row.get("crop"):
        name += f"c{row['crop']}"
    return name


def train_jobs():
    with open(SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            start, end = float(row["start_s"]), float(row["end_s"])
            yield (
                RAW_VIDEO_DIR / f"{row['video_id']}.mp4",
                RAW_KEYPOINT_DIR / row["class"] / f"{segment_name(row)}.npz",
                start,
                end,
                parse_crop(row.get("crop")),
            )


def find_test_video(name):
    for video in sorted(TEST_VIDEO_DIR.glob(f"{name}.*")):
        if video.suffix.lower() in {".mp4", ".mov", ".m4v"}:
            return video
    return TEST_VIDEO_DIR / f"{name}.mp4"


def test_segments():
    with open(TEST_SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_jobs():
    for row in test_segments():
        start, end = float(row["start_s"]), float(row["end_s"])
        yield (
            find_test_video(row["video"]),
            TEST_KEYPOINT_DIR / row["class"] / f"{row['video']}_{start:g}-{end:g}.npz",
            start,
            end,
            None,
        )


def _run(job):
    return extract_3d_keypoints(*job)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["train", "test"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    jobs = []
    if args.only in (None, "train"):
        jobs += list(train_jobs())
    if args.only in (None, "test"):
        jobs += list(test_jobs())

    missing = [j[0] for j in jobs if not j[0].exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} videos missing (run p0_download_videos.py first), "
            f"e.g. {missing[0]}"
        )

    print(f"Extracting {len(jobs)} clips with {args.workers} workers")
    with ProcessPoolExecutor(args.workers) as pool:
        for name, status in pool.map(_run, jobs):
            print(f"  {name}: {status}", flush=True)


if __name__ == "__main__":
    main()
