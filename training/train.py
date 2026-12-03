"""
Emotix AI - Training Pipeline (Baseline CNN & ResNet-18 Transfer Learning)
Supports:
- Model selection: `--model baseline` or `--model resnet18` (or `--compare` for both)
- Class imbalance handling: `--imbalance_strategy class_weights | weighted_sampler | none`
- Leakage-free splits via `load_fer2013_splits` (deduplication + corrupted filtering)
- Plotting and saving Training & Validation Loss and Accuracy curves

Usage:
    python training/train.py --model resnet18 --csv_path data/fer2013.csv --epochs 25
    python training/train.py --compare --synthetic --epochs 3
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.settings import settings
from src.model.architecture import build_emotion_model
from src.model.transforms import get_inference_transforms, get_train_transforms
from src.model.utils import count_parameters, save_checkpoint
from training.dataset import (
    FER2013Dataset,
    compute_class_weights,
    create_weighted_sampler,
    generate_synthetic_fer_data,
    load_fer2013_splits,
)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Runs one epoch of training."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluates loss, accuracy, and Macro F1 on validation data."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return running_loss / max(total, 1), correct / max(total, 1), macro_f1


def plot_training_curves(history: Dict[str, List[float]], model_type: str, save_path: Path) -> None:
    """Plots and saves Training/Validation Loss and Accuracy curves."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax1.set_title(f"{model_type} — Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Accuracy (%)")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Accuracy (%)")
    ax2.plot(epochs, [f * 100 for f in history["val_macro_f1"]], marker="^", linestyle="--", label="Val Macro F1 (%)")
    ax2.set_title(f"{model_type} — Accuracy & Macro F1 Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()
    print(f"[Emotix AI] Saved training curves -> {save_path}")


def run_training(
    model_type: str = "resnet18",
    csv_path: Optional[str] = "data/fer2013.csv",
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    imbalance_strategy: str = "class_weights",
    output_path: Optional[str] = None,
    metrics_dir: str = "outputs/metrics",
    use_synthetic: bool = False,
) -> Dict:
    """Trains either 'baseline' or 'resnet18' and records real validation metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(output_path or f"weights/{model_type}_fer2013_best.pth")
    metrics_out = Path(metrics_dir)
    metrics_out.mkdir(parents=True, exist_ok=True)

    # Use 48x48 native input for fast baseline CNN, 224x224 for ImageNet ResNet-18
    image_size = 48 if model_type == "baseline" else settings.IMAGE_SIZE
    train_tf = get_train_transforms(image_size=image_size)
    val_tf = get_inference_transforms(image_size=image_size)

    if use_synthetic or not csv_path or not Path(csv_path).exists():
        print(f"[Emotix AI] Training {model_type} on synthetic data (fer2013.csv not used).")
        train_imgs, train_lbls = generate_synthetic_fer_data(num_samples=210, imbalanced=True)
        val_imgs, val_lbls = generate_synthetic_fer_data(num_samples=70, imbalanced=True)
        train_ds = FER2013Dataset(train_imgs, train_lbls, transform=train_tf)
        val_ds = FER2013Dataset(val_imgs, val_lbls, transform=val_tf)
        data_source = "synthetic"
        split_stats: Dict = {"train": len(train_ds), "val": len(val_ds)}
    else:
        train_ds, val_ds, _, split_stats = load_fer2013_splits(
            Path(csv_path), train_transform=train_tf, eval_transform=val_tf, deduplicate=True
        )
        data_source = str(csv_path)

    # Handle class imbalance
    sampler = None
    shuffle = True
    class_weights = None
    if imbalance_strategy == "class_weights":
        class_weights = compute_class_weights(train_ds.labels, num_classes=settings.NUM_CLASSES).to(device)
    elif imbalance_strategy == "weighted_sampler":
        sampler = create_weighted_sampler(train_ds.labels, num_classes=settings.NUM_CLASSES)
        shuffle = False

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    try:
        model = build_emotion_model(
            num_classes=settings.NUM_CLASSES,
            pretrained=(model_type == "resnet18"),
            device=str(device),
            model_type=model_type,
        )
    except Exception as e:
        print(f"[Emotix AI] Pretrained weights unavailable ({e}); training from scratch.")
        model = build_emotion_model(
            num_classes=settings.NUM_CLASSES,
            pretrained=False,
            device=str(device),
            model_type=model_type,
        )

    total_params, trainable_params = count_parameters(model)
    print("=" * 65)
    print(f" [Emotix AI] Training {model_type.upper()} | Params: {total_params:,} (trainable: {trainable_params:,})")
    print(f" Device: {device} | ImageSize: {image_size} | Imbalance: {imbalance_strategy} | Source: {data_source}")
    print("=" * 65)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_val_f1 = -1.0
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_macro_f1 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["val_macro_f1"].append(round(val_macro_f1, 4))

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%} MacroF1: {val_macro_f1:.2%}"
        )

        # Save best checkpoint prioritized by Macro F1 (better for imbalanced datasets)
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_val_acc = val_acc
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_accuracy=val_acc,
                val_loss=val_loss,
                filepath=ckpt_path,
                metadata={
                    "model_type": model_type,
                    "image_size": image_size,
                    "imbalance_strategy": imbalance_strategy,
                    "val_macro_f1": val_macro_f1,
                    "trained_on_fer2013": data_source != "synthetic",
                    "epochs": epochs,
                    "lr": learning_rate,
                },
            )

    curves_path = metrics_out / f"{model_type}_training_curves.png"
    plot_training_curves(history, model_type, curves_path)

    result_summary = {
        "model_type": model_type,
        "data_source": data_source,
        "split_stats": split_stats,
        "total_params": total_params,
        "imbalance_strategy": imbalance_strategy,
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_macro_f1": round(best_val_f1, 4),
        "checkpoint_path": str(ckpt_path),
        "curves_path": str(curves_path),
        "history": history,
    }
    with open(metrics_out / f"{model_type}_history.json", "w", encoding="utf-8") as f:
        json.dump(result_summary, f, indent=2)

    return result_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Facial Expression Models (Baseline CNN / ResNet-18)")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "baseline"])
    parser.add_argument("--compare", action="store_true", help="Train both baseline CNN and ResNet-18 for comparison")
    parser.add_argument("--csv_path", type=str, default="data/fer2013.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--imbalance_strategy",
        type=str,
        default="class_weights",
        choices=["class_weights", "weighted_sampler", "none"],
    )
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset for smoke testing")
    args = parser.parse_args()

    if args.compare:
        baseline_res = run_training(
            model_type="baseline",
            csv_path=args.csv_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=1e-3,
            imbalance_strategy=args.imbalance_strategy,
            use_synthetic=args.synthetic,
        )
        resnet_res = run_training(
            model_type="resnet18",
            csv_path=args.csv_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            imbalance_strategy=args.imbalance_strategy,
            use_synthetic=args.synthetic,
        )
        print("\n=== Training Comparison Summary ===")
        print(f"Baseline CNN -> Best Val Acc: {baseline_res['best_val_accuracy']:.2%} | Macro F1: {baseline_res['best_val_macro_f1']:.2%}")
        print(f"ResNet-18    -> Best Val Acc: {resnet_res['best_val_accuracy']:.2%} | Macro F1: {resnet_res['best_val_macro_f1']:.2%}")
    else:
        run_training(
            model_type=args.model,
            csv_path=args.csv_path,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            imbalance_strategy=args.imbalance_strategy,
            output_path=args.output_path,
            use_synthetic=args.synthetic,
        )
