"""Evaluate on the unseen test videos and render demo videos.

    python scripts/p4_predict.py                 # test-set evaluation (final model + baseline)
    python scripts/p4_predict.py --render        # also write overlay videos to results/demo/
    python scripts/p4_predict.py --video path/to/clip.mp4   # predict a single new video

Prediction unit: windows of the length the model was trained on (final model:
see checkpoints/final_config.json; baseline: 30 frames), stride 15 frames.
A video's label is the class with the highest mean probability over its
windows; the overlay shows the per-moment prediction so that wrong moments
are visible.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import join_windows, lengthen, make_features  # noqa: E402
from models import ActionMLP, build_model  # noqa: E402
from p1_2_post_processing import TARGET_FPS, process  # noqa: E402
from p1_create_raw_keypoints import (extract_3d_keypoints, find_test_video,  # noqa: E402
                                     test_segments)
from p2_create_dataset import SEQ_LENGTH, STRIDE, create_sequences  # noqa: E402
from p3_2_experiments import clip_level, plot_cm  # noqa: E402

DATA = ROOT / "data" / "dataset"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "results" / "test"
DEMO_DIR = ROOT / "results" / "demo"


def load_final():
    cfg = json.load(open(CKPT / "final_config.json"))
    ck = torch.load(CKPT / "final_model.pth", weights_only=False)
    model = build_model(cfg["config"]["model"], cfg["seq_len"], cfg["n_features"],
                        len(cfg["classes"]), cfg.get("groups"))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    n = cfg["config"].get("win", 1)

    def predict(windows, clip=None):
        """windows: 1 s windows (30, 33, 3) in time order; clip: clip id of each.
        Returns (probabilities, index of the first 1 s window of each model window)."""
        windows = np.asarray(windows)
        clip = np.zeros(len(windows), int) if clip is None else np.asarray(clip)
        rows = lengthen(clip, n)
        if len(rows) == 0:
            return np.zeros((0, len(cfg["classes"]))), rows[:, 0]
        long = join_windows(windows, rows)
        F = np.stack([make_features(w, cfg["config"]["features"]) for w in long])
        X = torch.tensor((F - ck["mean"]) / ck["std"], dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(model(X), 1).numpy(), rows[:, 0]
    predict.window_frames = SEQ_LENGTH * n
    return predict, cfg["classes"], cfg["exp"]


def load_baseline(n_classes):
    model = ActionMLP(num_classes=n_classes)
    model.load_state_dict(torch.load(CKPT / "best_mlp.pth", weights_only=True))
    model.eval()

    def predict(windows, clip=None):
        X = torch.tensor(np.stack(windows).reshape(len(windows), SEQ_LENGTH, 99),
                         dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(model(X), 1).numpy(), np.arange(len(windows))
    predict.window_frames = SEQ_LENGTH
    return predict


def evaluate():
    npz = np.load(DATA / "test_windows.npz", allow_pickle=True)
    X, y, clip, clip_names = npz["X"], npz["y"], npz["clip"], list(npz["clip_names"])
    final, names, exp = load_final()
    models = {f"final ({exp})": final, "baseline MLP": load_baseline(len(names))}
    OUT.mkdir(parents=True, exist_ok=True)
    summary, per_video = {}, []
    for tag, fn in models.items():
        prob, idx = fn(X, clip)
        y_m, clip_m = y[idx], clip[idx]
        p = prob.argmax(1)
        cy, cp = clip_level(prob, y_m, clip_m)
        ex = np.array([n.split("_")[0] for n in names])
        summary[tag] = {"window_acc": float((p == y_m).mean()),
                        "video_acc": float((cy == cp).mean()),
                        "video_exercise_acc": float((ex[cy] == ex[cp]).mean()),
                        "n_videos": int(len(cy)), "n_windows": int(len(y_m))}
        slug = "final" if tag.startswith("final") else "baseline"
        plot_cm(y_m, p, names, f"Test (own recordings) - {tag}\nwindow acc {summary[tag]['window_acc']:.3f}, "
                f"video acc {summary[tag]['video_acc']:.3f} ({len(cy)} videos)",
                OUT / f"confusion_matrix_{slug}.png")
        for c, t, pr in zip(np.unique(clip_m), cy, cp):
            per_video.append({"model": tag, "video": clip_names[c], "true": names[t],
                              "pred": names[pr],
                              "confidence": float(prob[clip_m == c].mean(0).max())})
    json.dump({"summary": summary, "per_video": per_video}, open(OUT / "test_metrics.json", "w"),
              indent=1)
    for k, v in summary.items():
        print(f"{k:>20}: window acc {v['window_acc']:.3f} | video acc {v['video_acc']:.3f}"
              f" | exercise acc {v['video_exercise_acc']:.3f}")
    wrong = [d for d in per_video if d["model"].startswith("final") and d["true"] != d["pred"]]
    print(f"Wrong videos (final): {len(wrong)}")
    for d in wrong:
        print(f"  {d['video']}: predicted {d['pred']} ({d['confidence']:.2f})")


# ----------------------------------------------------------------- rendering
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]


def frame_probs(seq_len_frames, window_probs, starts, length):
    """Average the probabilities of every window covering each 30-fps frame.
    starts: index of each window's first 1 s window (its start frame / STRIDE)."""
    acc = np.zeros((seq_len_frames, window_probs.shape[1]))
    cnt = np.zeros(seq_len_frames)
    for k, pr in zip(starts, window_probs):
        s = k * STRIDE
        acc[s:s + length] += pr
        cnt[s:s + length] += 1
    cnt[cnt == 0] = np.nan
    return acc / cnt[:, None]


def render(video, out_path, predict, names, true_label=None, start=None, end=None):
    import mediapipe as mp
    tmp = DEMO_DIR / "_kp" / f"{out_path.stem}.npz"  # keypoints cache
    extract_3d_keypoints(video, tmp, start, end)
    seq, _ = process(tmp)
    windows = create_sequences(seq)
    prob, starts = predict(windows)
    probs = frame_probs(len(seq), prob, starts, predict.window_frames)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if start is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    w, h = int(cap.get(3)), int(cap.get(4))
    scale = 720 / max(w, h)
    W, H = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    panel = 300
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W + panel, H))
    pose = mp.solutions.pose.Pose(model_complexity=1)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (end is not None and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > end):
            break
        frame = cv2.resize(frame, (W, H))
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            pts = [(int(l.x * W), int(l.y * H)) for l in res.pose_landmarks.landmark]
            for a, b in EDGES:
                cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
            for k in range(11, 33):
                cv2.circle(frame, pts[k], 3, (0, 200, 255), -1)
        side = np.full((H, panel, 3), 30, np.uint8)
        k = min(int(i / fps * TARGET_FPS), len(probs) - 1)
        pr = probs[k]
        if np.isfinite(pr).all():
            top = int(pr.argmax())
            ok_pred = true_label is None or names[top] == true_label
            color = (80, 200, 80) if ok_pred else (60, 60, 230)
            cv2.rectangle(frame, (0, 0), (W, 44), (0, 0, 0), -1)
            cv2.putText(frame, f"{names[top]}  {pr[top]:.0%}", (10, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            for j in np.argsort(-pr)[:6]:
                y0 = 20 + 30 * list(np.argsort(-pr)).index(j)
                cv2.putText(side, names[j], (8, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (230, 230, 230), 1)
                cv2.rectangle(side, (165, y0), (165 + int(125 * pr[j]), y0 + 16),
                              color if j == top else (150, 150, 150), -1)
        if true_label:
            cv2.putText(side, f"true: {true_label}", (8, H - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (200, 200, 200), 1)
        writer.write(np.hstack([frame, side]))
        i += 1
    writer.release()
    pose.close()
    print(f"  demo -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--video")
    args = ap.parse_args()

    if args.video:
        predict, names, _ = load_final()
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        render(Path(args.video), DEMO_DIR / f"{Path(args.video).stem}_pred.mp4", predict, names)
        return

    evaluate()
    if args.render:
        predict, names, _ = load_final()
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        for row in test_segments():
            start, end = float(row["start_s"]), float(row["end_s"])
            out = DEMO_DIR / f"{row['class']}__{row['video']}_{start:g}-{end:g}.mp4"
            render(find_test_video(row["video"]), out, predict, names,
                   true_label=row["class"], start=start, end=end)


if __name__ == "__main__":
    main()
