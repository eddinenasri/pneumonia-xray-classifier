"""Evaluate the trained model ONCE on the held-out test set.

Usage:
    python src/evaluate.py --data_dir data/chest_xray --out_dir outputs --assets_dir assets

Prints the metrics with 95% bootstrap confidence intervals and saves three figures
for the README: confusion matrix, ROC curve, training curves.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from dataset import CLASSES, PneumoniaDataset, eval_transform, list_samples
from train import build_model


@torch.no_grad()
def predict_proba(model, loader, device):
    """Return (true labels, predicted probability of PNEUMONIA) for every image."""
    model.eval()
    all_labels, all_probs = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1)[:, 1]     # P(PNEUMONIA)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy":    (tp + tn) / len(y_true),
        "recall":      tp / (tp + fn),            # sensitivity: share of sick patients caught
        "specificity": tn / (tn + fp),            # share of healthy patients correctly cleared
        "precision":   tp / (tp + fp) if tp + fp else 0.0,
        "f1":          f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":     roc_auc_score(y_true, y_prob),
    }


def bootstrap_ci(y_true, y_prob, n_boot=1000, seed=0):
    """95% confidence interval for each metric: resample the test set with
    replacement many times and look at how much each metric moves."""
    rng = np.random.default_rng(seed)
    scores = {k: [] for k in metrics(y_true, y_prob)}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:        # AUC needs both classes present
            continue
        for k, v in metrics(y_true[idx], y_prob[idx]).items():
            scores[k].append(v)
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in scores.items()}


def plot_curves(history_path, path):
    with open(history_path) as f:
        h = json.load(f)
    epochs = range(1, len(h["train_loss"]) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, h["train_loss"], label="train loss")
    plt.plot(epochs, h["val_loss"], label="val loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Training curves")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/chest_xray")
    parser.add_argument("--out_dir", default="results/outputs")
    parser.add_argument("--assets_dir", default="results/assets")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    os.makedirs(args.assets_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(pretrained=False)          # architecture only; weights loaded below
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "best_model.pth"),
                                     map_location=device))
    model.to(device)

    test_samples = list_samples(os.path.join(args.data_dir, "test"))
    loader = DataLoader(PneumoniaDataset(test_samples, eval_transform),
                        batch_size=32, shuffle=False)
    y_true, y_prob = predict_proba(model, loader, device)

    # Baseline: a "model" that always answers the majority class.
    majority = np.bincount(y_true).argmax()
    print(f"Test set: {len(y_true)} images "
          f"(NORMAL {np.sum(y_true == 0)}, PNEUMONIA {np.sum(y_true == 1)})")
    print(f"Baseline 'always {CLASSES[majority]}' accuracy: {np.mean(y_true == majority):.3f}\n")

    point = metrics(y_true, y_prob, args.threshold)
    ci = bootstrap_ci(y_true, y_prob)
    print(f"{'metric':<12} {'value':>6}   95% CI")
    for k, v in point.items():
        print(f"{k:<12} {v:6.3f}   [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")

    # Confusion matrix
    y_pred = (y_prob >= args.threshold).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=CLASSES).plot(
        cmap="Blues", colorbar=False)
    plt.title("Confusion matrix (test)"); plt.tight_layout()
    plt.savefig(os.path.join(args.assets_dir, "confusion_matrix.png"), dpi=150); plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ResNet18 (AUC = {point['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="random guess")
    plt.xlabel("False positive rate (1 - specificity)"); plt.ylabel("True positive rate (recall)")
    plt.title("ROC curve (test)"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.assets_dir, "roc_curve.png"), dpi=150); plt.close()

    history_path = os.path.join(args.out_dir, "history.json")
    if os.path.exists(history_path):
        plot_curves(history_path, os.path.join(args.assets_dir, "training_curves.png"))
    print(f"\nFigures saved in {args.assets_dir}/")


if __name__ == "__main__":
    main()