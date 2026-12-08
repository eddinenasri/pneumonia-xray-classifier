"""Fine-tune a pretrained ResNet18 to classify chest X-rays as NORMAL or PNEUMONIA.

Usage:
    python src/train.py --data_dir data/chest_xray --out_dir outputs

Saves in out_dir:
    best_model.pth   weights of the epoch with the lowest validation loss
    history.json     train/val loss and val accuracy per epoch (for the curves)
    splits.json      which images went to train and val (reproducibility)

The test set is NOT used here. It is used once, in evaluate.py.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import (PneumoniaDataset, eval_transform, list_samples,
                     patient_split, train_transform)


def set_seed(seed):
    """Fix every source of randomness so a rerun gives the same results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)   # new head: 512 features -> 2 classes
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over the loader. Trains if an optimizer is given, otherwise only evaluates.
    Returns (average loss, accuracy)."""
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, n = 0.0, 0, 0

    with torch.set_grad_enabled(training):           # no graph built during evaluation
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()                # reset gradients from the previous batch
                loss.backward()                      # compute gradients
                optimizer.step()                     # update weights

            total_loss += loss.item() * labels.size(0)   # .item(): plain number, frees the graph
            correct += (outputs.argmax(1) == labels).sum().item()
            n += labels.size(0)

    return total_loss / n, correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/chest_xray")
    parser.add_argument("--out_dir", default="results/outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_pretrained", action="store_true", help="for quick tests only")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # The official val folder has only 16 images: too few to trust.
    # Merge it with train, then carve out our own validation set, split by patient.
    samples = (list_samples(os.path.join(args.data_dir, "train"))
               + list_samples(os.path.join(args.data_dir, "val")))
    train_samples, val_samples = patient_split(samples, val_fraction=0.15, seed=args.seed)
    with open(os.path.join(args.out_dir, "splits.json"), "w") as f:
        json.dump({"train": train_samples, "val": val_samples}, f)

    train_labels = np.array([label for _, label in train_samples])
    counts = np.bincount(train_labels, minlength=2)
    print(f"Train: {len(train_samples)} images (NORMAL {counts[0]}, PNEUMONIA {counts[1]})")
    print(f"Val:   {len(val_samples)} images")

    num_workers = 2 if device.type == "cuda" else 0   # parallel image loading on Kaggle
    train_loader = DataLoader(PneumoniaDataset(train_samples, train_transform),
                              batch_size=args.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(PneumoniaDataset(val_samples, eval_transform),
                            batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(pretrained=not args.no_pretrained).to(device)

    # Class weights: the rarer class (NORMAL) gets a bigger weight in the loss,
    # so the model cannot score well by always answering PNEUMONIA.
    class_weights = torch.tensor(len(train_labels) / (2 * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    print("Class weights:", class_weights.tolist())

    # AdamW = Adam with proper weight decay (a mild regularization).
    # lr 1e-4 rather than 1e-3: gentle updates so we don't erase what the
    # pretrained backbone learned on ImageNet.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Keep the epoch that does best on validation, not simply the last one.
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_model.pth"))
            marker = "  <- best, saved"
        print(f"Epoch {epoch:2d}/{args.epochs} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.3f}{marker}")

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print("Done. Best val loss:", round(best_val_loss, 4))


if __name__ == "__main__":
    main()