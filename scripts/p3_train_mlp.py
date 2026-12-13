"""Baseline: the reference MLP on raw keypoints (fold 0 held out).

Input : data/dataset/X_train.npy ... (N, 30, 99), labels.json
Output: checkpoints/best_mlp.pth
        results/baseline/confusion_matrix.png, training_curve.png, metrics.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from models import ActionMLP  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results" / "baseline"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def main():
    torch.manual_seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    labels = json.loads((DATA_DIR / "labels.json").read_text())
    class_names = sorted(labels, key=labels.get)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    print(f"Train {X_train.shape}, Val {X_val.shape}, classes {len(labels)}")

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                            batch_size=256)

    model = ActionMLP(num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_val_acc, best_pred = -1.0, None

    for epoch in range(EPOCHS):
        model.train()
        tl, tc = 0.0, 0
        for X, y in train_loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()

        model.eval()
        vl, preds = 0.0, []
        with torch.no_grad():
            for X, y in val_loader:
                logits = model(X)
                vl += criterion(logits, y).item() * len(y)
                preds.append(logits.argmax(1))
        preds = torch.cat(preds).numpy()

        train_acc, val_acc = tc / len(y_train), (preds == y_val).mean()
        history["train_acc"].append(train_acc)
        history["val_acc"].append(float(val_acc))
        history["train_loss"].append(tl / len(y_train))
        history["val_loss"].append(vl / len(y_val))
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss {tl / len(y_train):.4f} "
              f"Acc {train_acc:.3f} | Val Loss {vl / len(y_val):.4f} Acc {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc, best_pred = val_acc, preds
            torch.save(model.state_dict(), MODEL_DIR / "best_mlp.pth")

    # results
    cm = confusion_matrix(y_val, best_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=60, colorbar=False, cmap="Blues")
    ax.set_title(f"Baseline MLP (raw) - validation fold 0, acc {best_val_acc:.3f}")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("accuracy"); ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "training_curve.png", dpi=120)
    plt.close()

    report = classification_report(y_val, best_pred, labels=range(len(labels)),
                                   target_names=class_names, zero_division=0)
    print(report)
    metrics = {
        "best_val_acc": float(best_val_acc),
        "val_macro_f1": float(f1_score(y_val, best_pred, average="macro")),
        "final_train_acc": history["train_acc"][-1],
        "history": history,
    }
    (RESULT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (RESULT_DIR / "classification_report.txt").write_text(report)
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
