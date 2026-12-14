"""Channel-grouped 5-fold cross-validation for every experiment configuration.

    python scripts/p3_2_experiments.py --exp E0 E1 ...   # run some
    python scripts/p3_2_experiments.py --all             # run all
    python scripts/p3_2_experiments.py --final E5        # train final model on all data

Each experiment changes ONE thing relative to the experiment it builds on
(see EXPERIMENTS). Validation folds contain only YouTube channels (people,
places) that are absent from the training folds.

Outputs
  results/experiments/<exp>/confusion_matrix.png   (summed over the 5 folds)
  results/experiments/<exp>/metrics.json
  results/experiments.csv                          (one row per experiment)
  checkpoints/final_model.pth, final_config.json   (with --final)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import join_windows, lengthen, make_features, mirror, synthesize_mistake  # noqa: E402
from models import build_model  # noqa: E402

DATA = ROOT / "data" / "dataset"
RES = ROOT / "results" / "experiments"
CKPT = ROOT / "checkpoints"
SEEDS = 3  # every experiment = 5 folds x 3 seeds, to separate real effects from noise

# name: (builds_on, what changes, config)
BASE = dict(model="mlp", features="raw", standardize=False, mirror=False,
            class_weight=False, epochs=30, lr=1e-3, batch=16, weight_decay=0.0,
            two_stage=False, augment=0, win=1, synth=0.0)
EXPERIMENTS = {
    "E0": ("-", "baseline MLP on raw keypoints", dict(BASE)),
    "E1": ("E0", "body-centred normalised coordinates",
           dict(BASE, features="norm", standardize=True)),
    "E2": ("E1", "+ joint-angle / form features",
           dict(BASE, features="norm+angles", standardize=True)),
    "E3": ("E2", "temporal model: GRU instead of MLP",
           dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64)),
    "E4": ("E2", "temporal model: TCN instead of MLP",
           dict(BASE, features="norm+angles", standardize=True, model="tcn", batch=64)),
    "E5": ("E3", "+ left/right mirror augmentation + class-balanced loss",
           dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                mirror=True, class_weight=True)),
    "E6": ("E3", "angle features only (no coordinates)",
           dict(BASE, features="angles", standardize=True, model="gru", batch=64)),
    "E7": ("E5", "two-stage: exercise classifier, then balanced correct-vs-mistake per exercise",
           dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                mirror=True, class_weight=True, two_stage=True)),
    "E8": ("E7", "+ time-warp / joint-jitter augmentation (2 extra copies per window)",
           dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                mirror=True, class_weight=True, two_stage=True, augment=2)),
    "E9": ("E5", "ablation: raw coordinates instead of normalised coordinates + angles",
           dict(BASE, features="raw", standardize=True, model="gru", batch=64,
                mirror=True, class_weight=True)),
    "E10": ("E5", "2 s windows (60 frames) so that a window holds a whole repetition",
            dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                 mirror=True, class_weight=True, win=2)),
    "E11": ("E10", "3 s windows (90 frames)",
            dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                 mirror=True, class_weight=True, win=3)),
    "E12": ("E10", "+ synthetic mistakes made from correct reps of many people (0.5 per correct window)",
            dict(BASE, features="norm+angles", standardize=True, model="gru", batch=64,
                 mirror=True, class_weight=True, win=2, synth=0.5)),
}


_win_cache = {}


def with_window(data, n):
    """Dataset with windows n x 30 frames long (built from consecutive 1 s windows).
    Cached so that the arrays (and their feature cache entries) stay alive."""
    if n == 1:
        return data
    if n not in _win_cache:
        rows = lengthen(data["clip"], n)
        _win_cache[n] = {"X": join_windows(data["X"], rows),
                         **{k: data[k][rows[:, 0]] for k in ("y", "fold", "clip")}}
    return _win_cache[n]


def exercise_of(name):
    return name.split("_")[0]


def exercise_groups(names):
    """[[class indices of exercise 0], ...] in order of first appearance."""
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(exercise_of(n), []).append(i)
    return list(groups.values())


def augment_window(w, rng):
    """Random speed change (0.8-1.25x, resampled back to the window length)
    and small per-joint jitter. w: (T, 33, 3)."""
    T = len(w)
    speed = rng.uniform(0.8, 1.25)
    src = np.clip((np.arange(T) - T / 2) * speed + T / 2, 0, T - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    a = (src - lo)[:, None, None]
    out = w[lo] * (1 - a) + w[hi] * a
    return out + rng.normal(0, 0.01, size=(1, 33, 3)) + rng.normal(0, 0.003, size=out.shape)


_feat_cache = {}


def features(X, kind, mirrored=False):
    key = (id(X), kind, mirrored)
    if key not in _feat_cache:
        src = np.stack([mirror(w) for w in X]) if mirrored else X
        _feat_cache[key] = np.stack([make_features(w, kind) for w in src]).astype(np.float32)
    return _feat_cache[key]


def train_model(cfg, Xtr, ytr, n_classes, Xva=None, yva=None, seed=0, groups=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = Xtr.reshape(-1, Xtr.shape[-1]).mean(0) if cfg["standardize"] else 0.0
    std = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6 if cfg["standardize"] else 1.0
    if cfg["two_stage"]:
        model = build_model(cfg["model"], Xtr.shape[1], Xtr.shape[2], n_classes, groups)
        ex_of = np.zeros(n_classes, int)
        for e, g in enumerate(groups):
            ex_of[g] = e
        fit(model.exercise, cfg, Xtr, ex_of[ytr], len(groups), mean, std)
        for e, g in enumerate(groups):
            m = np.isin(ytr, g)
            local = np.searchsorted(g, ytr[m])
            fit(model.form[e], cfg, Xtr[m], local, len(g), mean, std)
        curve = []
        if Xva is not None:
            curve = [float(f1_score(yva, predict(model, Xva, mean, std).argmax(1), average="macro"))]
        return model, mean, std, curve
    model = build_model(cfg["model"], Xtr.shape[1], Xtr.shape[2], n_classes)
    curve = fit(model, cfg, Xtr, ytr, n_classes, mean, std, Xva, yva)
    return model, mean, std, curve


def fit(model, cfg, Xtr, ytr, n_classes, mean, std, Xva=None, yva=None):
    Xt = torch.tensor((Xtr - mean) / std, dtype=torch.float32)
    yt = torch.tensor(ytr)
    weight = None
    if cfg["class_weight"]:
        cnt = np.bincount(ytr, minlength=n_classes).astype(np.float32)
        weight = torch.tensor(cnt.sum() / (n_classes * np.maximum(cnt, 1)))
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    curve = []
    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = crit(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        if Xva is not None:
            p = predict(model, Xva, mean, std).argmax(1)
            curve.append(float(f1_score(yva, p, average="macro")))
    return curve


def predict(model, X, mean, std):
    model.eval()
    with torch.no_grad():
        Xv = torch.tensor((X - mean) / std, dtype=torch.float32)
        out = [torch.softmax(model(Xv[i:i + 1024]), 1) for i in range(0, len(Xv), 1024)]
    return torch.cat(out).numpy()


def clip_level(prob, y, clip):
    ids = np.unique(clip)
    yp = np.array([prob[clip == c].mean(0).argmax() for c in ids])
    yt = np.array([y[clip == c][0] for c in ids])
    return yt, yp


def plot_cm(y, p, names, title, path):
    cm = confusion_matrix(y, p, labels=range(len(names)))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    # exercise blocks
    for k in range(0, len(names), 2):
        ax.add_patch(plt.Rectangle((k - .5, k - .5), 2, 2, fill=False, ec="red", lw=1))
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def training_set(cfg, X, y, idx, seed=0, names=None):
    """Features of X[idx] plus the configured extra copies (mirror, augmentation,
    synthetic mistakes)."""
    F = features(X, cfg["features"])
    parts, labels = [F[idx]], [y[idx]]
    if cfg["mirror"]:
        parts.append(features(X, cfg["features"], mirrored=True)[idx])
        labels.append(y[idx])
    rng = np.random.default_rng(seed)
    for _ in range(cfg["augment"]):
        aug = [augment_window(w, rng) for w in X[idx]]
        parts.append(np.stack([make_features(w, cfg["features"]) for w in aug]).astype(np.float32))
        labels.append(y[idx])
    if cfg["synth"]:
        # correct window of exercise e -> synthetic window labelled as e's mistake class
        mistake = {names.index(n): next(i for i, m in enumerate(names)
                                        if exercise_of(m) == exercise_of(n) and m != n)
                   for n in names if n.endswith("_correct")}
        src = [i for i in np.where(idx)[0] if y[i] in mistake]
        src = rng.choice(src, int(cfg["synth"] * len(src)), replace=False)
        syn = [synthesize_mistake(X[i], exercise_of(names[y[i]]), rng) for i in src]
        parts.append(np.stack([make_features(w, cfg["features"]) for w in syn]).astype(np.float32))
        labels.append(np.array([mistake[y[i]] for i in src]))
    return np.concatenate(parts), np.concatenate(labels)


def run(exp, data, names):
    parent, change, cfg = EXPERIMENTS[exp]
    data = with_window(data, cfg["win"])
    X, y, fold, clip = data["X"], data["y"], data["fold"], data["clip"]
    F = features(X, cfg["features"])
    ex = np.array([exercise_of(n) for n in names])
    groups = exercise_groups(names)

    all_y, all_p, all_prob, per_fold, curves = [], [], [], [], []
    t0 = time.time()
    for seed in range(SEEDS):
        for f in range(fold.max() + 1):
            tr, va = fold != f, fold == f
            Xtr, ytr = training_set(cfg, X, y, tr, seed=100 * seed + f, names=names)
            model, mean, std, curve = train_model(cfg, Xtr, ytr, len(names), F[va], y[va],
                                                  seed=100 * seed + f, groups=groups)
            prob = predict(model, F[va], mean, std)
            p = prob.argmax(1)
            cy, cp = clip_level(prob, y[va], clip[va])
            per_fold.append({
                "acc": float((p == y[va]).mean()),
                "macro_f1": float(f1_score(y[va], p, average="macro")),
                "clip_acc": float((cy == cp).mean()),
                "exercise_acc": float((ex[p] == ex[y[va]]).mean()),
                "form_acc_given_exercise": float(
                    (p == y[va])[ex[p] == ex[y[va]]].mean()),
            })
            curves.append(curve)
            all_y.append(y[va]); all_p.append(p); all_prob.append(prob)
            print(f"  {exp} seed {seed} fold {f}: " + " ".join(f"{k}={v:.3f}" for k, v in per_fold[-1].items()),
                  flush=True)

    out = RES / exp
    out.mkdir(parents=True, exist_ok=True)
    yy, pp = np.concatenate(all_y), np.concatenate(all_p)
    summary = {k: (float(np.mean([d[k] for d in per_fold])),
                   float(np.std([d[k] for d in per_fold]))) for k in per_fold[0]}
    plot_cm(yy, pp, names,
            f"{exp}: {change}\nwindow acc {summary['acc'][0]:.3f} ± {summary['acc'][1]:.3f}, "
            f"macro-F1 {summary['macro_f1'][0]:.3f} (5-fold x {SEEDS} seeds, unseen channels)",
            out / "confusion_matrix.png")
    per_class_f1 = f1_score(yy, pp, average=None, labels=range(len(names)))
    json.dump({"builds_on": parent, "change": change, "config": cfg, "per_fold": per_fold,
               "summary": summary, "val_curve_macro_f1": np.mean(curves, 0).tolist(),
               "per_class_f1": dict(zip(names, per_class_f1.round(3).tolist())),
               "seconds": round(time.time() - t0)},
              open(out / "metrics.json", "w"), indent=1)
    return summary, change, parent


def write_table():
    rows = []
    for exp in EXPERIMENTS:
        m = RES / exp / "metrics.json"
        if m.exists():
            d = json.load(open(m))
            s = d["summary"]
            rows.append([exp, d["builds_on"], d["change"]] +
                        [f"{s[k][0]:.3f} ± {s[k][1]:.3f}" for k in
                         ("acc", "macro_f1", "clip_acc", "exercise_acc", "form_acc_given_exercise")])
    with open(ROOT / "results" / "experiments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp", "builds_on", "change", "window_acc", "macro_f1", "clip_acc",
                    "exercise_acc", "form_acc_given_exercise"])
        w.writerows(rows)
    for r in rows:
        print(" | ".join(r))
    plot_summary()


def plot_summary():
    """Bar chart of the main metrics of every experiment -> results/experiments.png"""
    exps, vals = [], {k: [] for k in ("macro_f1", "clip_acc", "exercise_acc")}
    for exp in EXPERIMENTS:
        m = RES / exp / "metrics.json"
        if m.exists():
            s = json.load(open(m))["summary"]
            exps.append(exp)
            for k in vals:
                vals[k].append(s[k])
    if not exps:
        return
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(exps))
    for i, (k, label) in enumerate([("macro_f1", "macro-F1 (10 classes)"),
                                    ("clip_acc", "clip accuracy"),
                                    ("exercise_acc", "exercise accuracy")]):
        mu = [v[0] for v in vals[k]]
        sd = [v[1] for v in vals[k]]
        ax.bar(x + (i - 1) * 0.27, mu, 0.27, yerr=sd, capsize=2, label=label)
    ax.set_xticks(x, exps)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"mean ± std over 5 folds x {SEEDS} seeds")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8)
    ax.set_title("Channel-grouped cross-validation (validation channels never seen in training)")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "experiments.png", dpi=130)
    plt.close()


def train_final(exp, data, names):
    _, change, cfg = EXPERIMENTS[exp]
    data = with_window(data, cfg["win"])
    X, y = data["X"], data["y"]
    F = features(X, cfg["features"])
    groups = exercise_groups(names) if cfg["two_stage"] else None
    Xtr, ytr = training_set(cfg, X, y, np.ones(len(y), bool), names=names)
    model, mean, std, _ = train_model(cfg, Xtr, ytr, len(names), groups=groups)
    CKPT.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std},
               CKPT / "final_model.pth")
    json.dump({"exp": exp, "change": change, "config": cfg, "classes": names, "groups": groups,
               "seq_len": int(F.shape[1]), "n_features": int(F.shape[2])},
              open(CKPT / "final_config.json", "w"), indent=1)
    print(f"Saved final model ({exp}) -> checkpoints/final_model.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--final")
    args = ap.parse_args()

    npz = np.load(DATA / "train_windows.npz", allow_pickle=True)
    data = {k: npz[k] for k in ("X", "y", "fold", "clip")}
    labels = json.load(open(DATA / "labels.json"))
    names = sorted(labels, key=labels.get)
    torch.set_num_threads(8)

    exps = list(EXPERIMENTS) if args.all else args.exp
    for e in exps:
        print(f"== {e}: {EXPERIMENTS[e][1]}")
        run(e, data, names)
    if exps:
        write_table()
    if args.final:
        train_final(args.final, data, names)


if __name__ == "__main__":
    main()
