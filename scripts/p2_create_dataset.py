"""Cut processed clips into fixed-length windows and assign cross-validation folds.

Input : data/processed/train/<class>/<video>_<start>-<end>.npy  (T, 33, 3)
        data/processed/test/<class>/<name>.npy
        data/segments.csv (video -> channel)
Output: data/dataset/train_windows.npz  X (N, 30, 33, 3), y, fold, clip, channel
        data/dataset/test_windows.npz   X, y, clip
        data/dataset/labels.json
        data/dataset/X_train.npy ... X_val.npy  (N, 30, 99) - fold 0 held out,
        same format as the baseline training script expects

Split rule: the unit of splitting is the YouTube CHANNEL (= person / place).
All clips of a channel - even clips of different classes cut from the same
video - land in the same fold, so validation always contains people the model
has never seen. Folds are balanced greedily so every fold has every class.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
SEGMENTS_CSV = ROOT / "data" / "segments.csv"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30   # 1 s at 30 fps
STRIDE = 15
N_FOLDS = 5


def create_sequences(motion, seq_len=SEQ_LENGTH, stride=STRIDE):
    """(T, 33, 3) -> list of (seq_len, 33, 3) windows."""
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    return [motion[s:s + seq_len] for s in range(0, len(motion) - seq_len + 1, stride)]


def load_channels():
    with open(SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        return {row["video_id"]: row["channel"] for row in csv.DictReader(f)}


def assign_folds(channel_class_counts, classes):
    """Greedy balancing on class SHARES (not raw window counts), so that the few
    channels of a rare class are spread over different folds.
    Channels holding the largest share of some class are placed first."""
    vecs = {}
    for ch, counts in channel_class_counts.items():
        vec = np.zeros(len(classes))
        for cls, n in counts.items():
            vec[classes.index(cls)] = n
        vecs[ch] = vec
    total = np.maximum(sum(vecs.values()), 1)
    share = {ch: v / total for ch, v in vecs.items()}

    load = np.zeros((N_FOLDS, len(classes)))       # windows per fold x class
    load_share = np.zeros((N_FOLDS, len(classes)))  # class share per fold x class
    folds = {}
    for ch in sorted(share, key=lambda c: -share[c].max()):
        # cost = how much of the channel's classes the fold already holds
        cost = [load_share[f] @ share[ch] + 1e-3 * load_share[f].sum() for f in range(N_FOLDS)]
        f = int(np.argmin(cost))
        folds[ch] = f
        load[f] += vecs[ch]
        load_share[f] += share[ch]
    return folds, load


def build_train(labels, channels):
    X, y, clip, chan = [], [], [], []
    clip_names = []
    for cls, label in labels.items():
        for path in sorted((PROC_DIR / "train" / cls).glob("*.npy")):
            video_id = path.stem.rsplit("_", 1)[0]
            if video_id not in channels:
                raise KeyError(f"{video_id} missing from segments.csv")
            windows = create_sequences(np.load(path))
            if not windows:
                print(f"  skipped (too short): {path.name}")
                continue
            clip_names.append(f"{cls}/{path.stem}")
            X += windows
            y += [label] * len(windows)
            clip += [len(clip_names) - 1] * len(windows)
            chan += [channels[video_id]] * len(windows)
    return (np.asarray(X, np.float32), np.asarray(y, np.int64),
            np.asarray(clip), np.asarray(chan), clip_names)


def build_test(labels):
    """Test windows. A class folder that is not one of the trained classes (e.g.
    ohp_other: a press mistake outside the 10 classes) gets label -1: it only
    counts in the correct-vs-mistake check of p4_predict.py."""
    X, y, clip, clip_names = [], [], [], []
    others = sorted(p.name for p in (PROC_DIR / "test").iterdir()
                    if p.is_dir() and p.name not in labels)
    for cls, label in [*labels.items(), *((c, -1) for c in others)]:
        for path in sorted((PROC_DIR / "test" / cls).glob("*.npy")):
            windows = create_sequences(np.load(path))
            if not windows:
                continue
            clip_names.append(f"{cls}/{path.stem}")
            X += windows
            y += [label] * len(windows)
            clip += [len(clip_names) - 1] * len(windows)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(clip), clip_names


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    classes = sorted(p.name for p in (PROC_DIR / "train").iterdir() if p.is_dir())
    labels = {c: i for i, c in enumerate(classes)}
    channels = load_channels()

    X, y, clip, chan, clip_names = build_train(labels, channels)

    counts = defaultdict(lambda: defaultdict(int))
    for c, lab in zip(chan, y):
        counts[c][classes[lab]] += 1
    fold_of, load = assign_folds(counts, classes)
    fold = np.array([fold_of[c] for c in chan])

    np.savez_compressed(
        OUTPUT_DIR / "train_windows.npz", X=X, y=y, fold=fold, clip=clip,
        channel=chan, clip_names=np.array(clip_names),
    )

    # baseline-compatible arrays: fold 0 = validation, raw (N, 30, 99)
    val = fold == 0
    flat = X.reshape(len(X), SEQ_LENGTH, 99)
    np.save(OUTPUT_DIR / "X_train.npy", flat[~val])
    np.save(OUTPUT_DIR / "y_train.npy", y[~val])
    np.save(OUTPUT_DIR / "X_val.npy", flat[val])
    np.save(OUTPUT_DIR / "y_val.npy", y[val])

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    test_dir = PROC_DIR / "test"
    if test_dir.exists() and any(test_dir.glob("*/*.npy")):
        Xt, yt, ct, names = build_test(labels)
        np.savez_compressed(OUTPUT_DIR / "test_windows.npz", X=Xt, y=yt, clip=ct,
                            clip_names=np.array(names))
        print(f"Test: {len(names)} videos, {len(Xt)} windows")

    print(f"Train: {len(clip_names)} clips, {len(X)} windows, "
          f"{len(set(chan))} channels")
    print("Windows per fold x class:")
    print("      " + " ".join(f"{c[:12]:>12}" for c in classes))
    for f in range(N_FOLDS):
        print(f"fold{f} " + " ".join(f"{int(n):>12}" for n in load[f]))


if __name__ == "__main__":
    main()
