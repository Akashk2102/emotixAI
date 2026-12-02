"""
Emotix AI - ResNet-18 Transfer Learning Training Pipeline on FER2013

Theoretical & Hyperparameter Tuning Rationale:
----------------------------------------------
1. Transfer Learning with ResNet-18:
   - Early conv filters (edges, color gradients) are shared across ImageNet and human faces.
   - We fine-tune the backbone with a small initial learning rate (1e-4) to prevent catastrophic forgetting.
2. Label Smoothing (0.1):
   - FER2013 has known human labeling subjectivity (e.g. distinguishing 'Fear' from 'Surprise', or 'Neutral' from 'Sad').
   - Label smoothing prevents overconfidence by replacing hard one-hot targets (1.0) with soft targets (0.9 + 0.1/K).
3. Cosine Annealing Learning Rate Scheduler:
   - Starts at initial lr, smoothly decays following a cosine curve to lr_min, escaping sharp saddle points.
4. Data Augmentation:
   - Horizontal flips, subtle rotation, and random cropping expand the 28,709 training samples.
"""

import os
import sys
import argparse
import time
from typing import Optional, Tuple
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config.settings import settings
from src.model.architecture import EmotionResNet18
from src.model.transforms import get_train_transforms, get_inference_transforms
from src.model.utils import save_checkpoint
from training.dataset import load_fer2013_from_csv, generate_synthetic_fer_data, FER2013Dataset


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> tuple[float, float]:
    """Runs one epoch of model training."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training Batch", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> tuple[float, float]:
    """Evaluates the model on validation data without gradient computation."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def run_training(
    csv_path: Optional[str] = None,
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    output_path: str = "weights/resnet18_fer2013_best.pth",
    use_synthetic: bool = False
) -> None:
    """Orchestrates full training pipeline with checkpoint saving."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(" [Emotix AI] Training ResNet-18 on FER2013")
    print(f" Device: {device} | Epochs: {epochs} | Batch Size: {batch_size} | LR: {learning_rate}")
    print("=" * 60)

    # 1. Transforms
    train_tf = get_train_transforms(image_size=settings.IMAGE_SIZE)
    val_tf = get_inference_transforms(image_size=settings.IMAGE_SIZE)

    # 2. Datasets
    if use_synthetic or not csv_path or not Path(csv_path).exists():
        print("[Emotix AI] Using synthetic dataset for demonstration/pipeline verification.")
        train_imgs, train_lbls = generate_synthetic_fer_data(num_samples=280)
        val_imgs, val_lbls = generate_synthetic_fer_data(num_samples=70)
        train_ds = FER2013Dataset(train_imgs, train_lbls, transform=train_tf)
        val_ds = FER2013Dataset(val_imgs, val_lbls, transform=val_tf)
    else:
        csv_file = Path(csv_path)
        train_ds = load_fer2013_from_csv(csv_file, split="Training", transform=train_tf)
        val_ds = load_fer2013_from_csv(csv_file, split="PublicTest", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # 3. Model Architecture
    model = EmotionResNet18(num_classes=settings.NUM_CLASSES, pretrained=True).to(device)

    # 4. Loss Function with Label Smoothing (crucial for noisy FER2013 labels)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 5. Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0

    # 6. Training Loop
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2%}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_accuracy=val_acc,
                val_loss=val_loss,
                filepath=Path(output_path),
                metadata={"epochs": epochs, "lr": learning_rate}
            )

    print(f"\n[Emotix AI] Training complete! Best validation accuracy achieved: {best_val_acc:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-18 on FER2013")
    parser.add_argument("--csv_path", type=str, default="data/fer2013.csv", help="Path to fer2013.csv")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--output_path", type=str, default="weights/resnet18_fer2013_best.pth", help="Checkpoint path")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic dataset for quick testing")
    args = parser.parse_args()

    run_training(
        csv_path=args.csv_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        output_path=args.output_path,
        use_synthetic=args.synthetic
    )
