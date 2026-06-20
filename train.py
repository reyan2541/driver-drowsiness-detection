"""
Train drowsiness classifier with transfer learning (EfficientNet-B0).

Usage:
    python train.py
    python train.py --epochs 15 --batch-size 32
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from src.config import (
    BACKBONE,
    BATCH_SIZE,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    CROPPED_DATA_DIR,
    FINE_TUNE_LR,
    LEARNING_RATE,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUM_EPOCHS,
    RANDOM_SEED,
    RESULTS_DIR,
    TRAIN_SPLIT,
)
from src.model import build_model, freeze_backbone, save_class_names, unfreeze_last_blocks

FAILURE_DIR = RESULTS_DIR / "failure_cases"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def stratified_split_indices(labels: list, train_ratio=0.8, seed=42):
    """Return train/val index lists stratified by label."""
    labels = np.array(labels)
    train_idx, val_idx = [], []
    rng = np.random.RandomState(seed)
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        split = int(len(cls_idx) * train_ratio)
        train_idx.extend(cls_idx[:split].tolist())
        val_idx.extend(cls_idx[split:].tolist())
    return train_idx, val_idx


def stratified_split(dataset, train_ratio=0.8, seed=42):
    labels = [dataset.samples[i][1] for i in range(len(dataset))]
    train_idx, val_idx = stratified_split_indices(labels, train_ratio, seed)
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def _compute_class_weights(train_set, num_classes: int, device) -> torch.Tensor:
    """Inverse-frequency class weights for imbalanced data."""
    counts = np.zeros(num_classes, dtype=np.float32)
    base = train_set.dataset
    for idx in train_set.indices:
        label = base.samples[idx][1]
        counts[label] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def subsample_dataset(dataset, max_per_class: int, seed: int = 42):
    """Limit samples per class for faster training."""
    labels = np.array([dataset.samples[i][1] for i in range(len(dataset))])
    rng = np.random.RandomState(seed)
    selected = []
    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        selected.extend(cls_idx[:max_per_class].tolist())
    rng.shuffle(selected)
    return Subset(dataset, selected)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    avg_loss = total_loss / len(all_labels)
    return avg_loss, acc, f1, all_labels, all_preds


def save_failure_cases(dataset, val_subset, y_true, y_pred, class_names, max_cases=5):
    FAILURE_DIR.mkdir(parents=True, exist_ok=True)
    val_indices = val_subset.indices
    failures = []

    for i, (true, pred) in enumerate(zip(y_true, y_pred)):
        if true != pred:
            failures.append((val_indices[i], class_names[true], class_names[pred]))

    import shutil
    for j, (idx, true_lbl, pred_lbl) in enumerate(failures[:max_cases]):
        src_path, _ = dataset.samples[idx]
        dest = FAILURE_DIR / f"fail_{j+1}_true_{true_lbl}_pred_{pred_lbl}.jpg"
        shutil.copy2(src_path, dest)

    return len(failures[:max_cases])


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - Drowsiness Detection")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-dir", type=str, default=str(CROPPED_DATA_DIR))
    parser.add_argument("--max-per-class", type=int, default=0, help="Limit samples per class (0=all)")
    args = parser.parse_args()

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    if not data_dir.exists() or not any(data_dir.iterdir()):
        print(f"No cropped data at {data_dir}. Run: python scripts/download_data.py && python scripts/prepare_dataset.py")
        return

    train_tf, val_tf = get_transforms()
    base_dataset = datasets.ImageFolder(str(data_dir))

    if args.max_per_class > 0:
        selected = subsample_dataset(base_dataset, args.max_per_class, RANDOM_SEED).indices
        print(f"Subsampled to max {args.max_per_class} per class -> {len(selected)} images")
    else:
        selected = list(range(len(base_dataset)))

    labels = [base_dataset.samples[i][1] for i in selected]
    train_rel, val_rel = stratified_split_indices(labels, TRAIN_SPLIT, RANDOM_SEED)
    train_indices = [selected[i] for i in train_rel]
    val_indices = [selected[i] for i in val_rel]

    train_full = datasets.ImageFolder(str(data_dir), transform=train_tf)
    val_full = datasets.ImageFolder(str(data_dir), transform=val_tf)
    class_names = train_full.classes
    print(f"Classes: {class_names}")

    train_set = Subset(train_full, train_indices)
    val_set = Subset(val_full, val_indices)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Train: {len(train_set)} | Val: {len(val_set)}")

    model = build_model(num_classes=len(class_names), backbone=BACKBONE, pretrained=True)
    model.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=_compute_class_weights(train_set, len(class_names), device)
    )

    # Phase 1: train head only
    freeze_backbone(model, BACKBONE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    best_f1 = 0.0
    best_y_true, best_y_pred = [], []
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}

    head_epochs = max(5, args.epochs // 3)
    print(f"\n=== Phase 1: Train classifier head ({head_epochs} epochs) ===")
    for epoch in range(head_epochs):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, vf1, _, _ = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        history["val_f1"].append(vf1)
        print(f"Epoch {epoch+1}/{head_epochs} | train_acc={ta:.4f} | val_acc={va:.4f} | val_f1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1

    # Phase 2: fine-tune
    fine_epochs = args.epochs - head_epochs
    print(f"\n=== Phase 2: Fine-tune ({fine_epochs} epochs) ===")
    unfreeze_last_blocks(model, BACKBONE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=FINE_TUNE_LR)

    for epoch in range(fine_epochs):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, vf1, y_true, y_pred = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        history["val_f1"].append(vf1)
        print(f"Epoch {head_epochs+epoch+1}/{args.epochs} | train_acc={ta:.4f} | val_acc={va:.4f} | val_f1={vf1:.4f}")

        if vf1 >= best_f1:
            best_f1 = vf1
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "backbone": BACKBONE,
                "val_acc": va,
                "val_f1": vf1,
            }, MODEL_PATH)
            save_class_names(class_names)
            best_y_true, best_y_pred = y_true, y_pred

    # Final evaluation
    print("\n=== Final Evaluation ===")
    report = classification_report(best_y_true, best_y_pred, target_names=class_names)
    print(report)

    acc = accuracy_score(best_y_true, best_y_pred)
    f1 = f1_score(best_y_true, best_y_pred, average="macro")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "accuracy": round(acc, 4),
        "f1_macro": round(f1, 4),
        "classification_report": report,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "class_names": class_names,
        "class_distribution": {
            cls: len(list((data_dir / cls).glob("*.jpg"))) + len(list((data_dir / cls).glob("*.png")))
            for cls in class_names
        },
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(best_y_true, best_y_pred, class_names, CONFUSION_MATRIX_PATH)
    n_fail = save_failure_cases(val_full, val_set, best_y_true, best_y_pred, class_names)
    print(f"Saved {n_fail} failure cases to {FAILURE_DIR}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
