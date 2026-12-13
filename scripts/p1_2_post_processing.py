"""Clean raw keypoints so that every clip has the same time scale and no gaps.

For every .npz in data/raw_keypoints and data/test_keypoints:
  1. fill frames where no person was detected (linear interpolation);
     clips with more than MAX_MISSING missing frames are dropped
  2. resample to TARGET_FPS (sources are 24-60 fps; a 30-frame window
     must always mean one second)
  3. remove high-frequency jitter with a Savitzky-Golay filter
  4. test recordings only: trim the idle (standing) parts at both ends

Output: data/processed/{train,test}/<class>/<name>.npy  with shape (T, 33, 3)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "train": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
}
OUT_DIR = ROOT / "data" / "processed"

TARGET_FPS = 30
MAX_MISSING = 0.3
SMOOTH_WINDOW = 7  # frames at 30 fps (~0.23 s)
SMOOTH_ORDER = 2


def load_raw_keypoints(npz_path):
    """Return (frame_ids, (N, 33, 3) xyz, number of source frames, fps)."""
    npz = np.load(npz_path, allow_pickle=True)
    data = npz["data"]
    fps = float(npz["fps"]) if "fps" in npz else 30.0
    if data.size == 0:
        return np.array([]), np.empty((0, 33, 3)), 0, fps
    frames = data[:, 0].astype(int)
    order = np.lexsort((data[:, 1], frames))
    data = data[order]
    frame_ids = np.unique(data[:, 0].astype(int))
    xyz = data[:, 2:5].reshape(len(frame_ids), 33, 3)
    n_frames = int(frame_ids.max()) + 1
    return frame_ids, xyz, n_frames, fps


def fill_missing(frame_ids, xyz, n_frames):
    """Linear interpolation over frames without a detection."""
    full = np.empty((n_frames, 33, 3))
    t = np.arange(n_frames)
    flat = xyz.reshape(len(frame_ids), -1)
    for j in range(flat.shape[1]):
        full.reshape(n_frames, -1)[:, j] = np.interp(t, frame_ids, flat[:, j])
    return full


def resample(seq, fps, target_fps=TARGET_FPS):
    if abs(fps - target_fps) < 0.5:
        return seq
    duration = (len(seq) - 1) / fps
    t_src = np.arange(len(seq)) / fps
    t_dst = np.arange(0, duration + 1e-9, 1 / target_fps)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(len(t_dst), 33, 3)


def smooth(seq):
    if len(seq) < SMOOTH_WINDOW:
        return seq
    return savgol_filter(seq, SMOOTH_WINDOW, SMOOTH_ORDER, axis=0)


def process(npz_path):
    frame_ids, xyz, n_frames, fps = load_raw_keypoints(npz_path)
    if n_frames == 0:
        return None, 1.0
    missing = 1 - len(frame_ids) / n_frames
    if missing > MAX_MISSING:
        return None, missing
    seq = fill_missing(frame_ids, xyz, n_frames)
    seq = resample(seq, fps)
    seq = smooth(seq)
    if "test_keypoints" in npz_path.parts:
        seq = trim_idle(seq)
    return seq.astype(np.float32), missing


def trim_idle(seq, pad_s=0.5):
    """Test recordings: cut the standing-still parts before the first and after
    the last repetition (walking to/from the phone, waiting)."""
    speed = np.linalg.norm(np.diff(seq, axis=0), axis=-1).mean(-1)
    k = TARGET_FPS
    speed = np.convolve(speed, np.ones(k) / k, mode="same")
    active = np.where(speed > 0.25 * np.percentile(speed, 90))[0]
    if len(active) < TARGET_FPS:
        return seq
    pad = int(pad_s * TARGET_FPS)
    return seq[max(0, active[0] - pad):active[-1] + pad + 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(SOURCES))
    args = parser.parse_args()

    report = {}
    for split, src in SOURCES.items():
        if args.only and split != args.only:
            continue
        paths = sorted(src.glob("*/*.npz"))
        print(f"[{split}] {len(paths)} clips")
        for path in paths:
            seq, missing = process(path)
            key = f"{split}/{path.parent.name}/{path.stem}"
            if seq is None:
                print(f"  dropped {key} (missing {missing:.0%})")
                report[key] = {"dropped": True, "missing": round(missing, 3)}
                continue
            out = OUT_DIR / split / path.parent.name / f"{path.stem}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, seq)
            report[key] = {"frames": len(seq), "missing": round(missing, 3)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "post_processing_report.json", "w") as f:
        json.dump(report, f, indent=1)
    kept = sum(1 for r in report.values() if not r.get("dropped"))
    print(f"Done: kept {kept}/{len(report)} clips")


if __name__ == "__main__":
    main()
