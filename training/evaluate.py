"""
Emotix AI - Model Evaluation & Metrics Reporting
Computes overall accuracy, class-by-class precision/recall, and generates a confusion matrix.
"""

import os
import sys
import argparse
from typing import Optional, List
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from config.settings import settings, EMOTION_CLASSES
from src.model.architecture import build_emotion_model
from src.model.transforms import get_inference_transforms
from training.dataset import load_fer2013_from_csv, generate_synthetic_fer_data, FER2013Dataset


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path: str = "confusion_matrix.png") -> None:
    """Plots and saves normalized confusion matrix."""
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Normalized Confusion Matrix (ResNet-18 on FER2013)",
        ylabel="True Emotion Label",
        xlabel="Predicted Emotion Label"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate values inside cells
    thresh = cm_norm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > thresh else "black"
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[Emotix AI] Confusion matrix figure saved to: {save_path}")


@torch.no_grad()
def evaluate_model(
    weights_path: str = "weights/resnet18_fer2013_best.pth",
    csv_path: Optional[str] = "data/fer2013.csv",
    use_synthetic: bool = False,
    cm_output: str = "confusion_matrix.png"
) -> None:
    """Evaluates the trained model against the test set."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print(" [Emotix AI] Evaluating ResNet-18 Model Performance")
    print(f" Checkpoint: {weights_path} | Device: {device}")
    print("=" * 60)

    val_tf = get_inference_transforms(image_size=settings.IMAGE_SIZE)

    if use_synthetic or not csv_path or not Path(csv_path).exists():
        print("[Emotix AI] Using synthetic dataset for demonstration/pipeline verification.")
        test_imgs, test_lbls = generate_synthetic_fer_data(num_samples=140)
        test_ds = FER2013Dataset(test_imgs, test_lbls, transform=val_tf)
    else:
        test_ds = load_fer2013_from_csv(Path(csv_path), split="PrivateTest", transform=val_tf)

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = build_emotion_model(
        num_classes=settings.NUM_CLASSES,
        pretrained=False,
        device=device,
        weights_path=weights_path if Path(weights_path).exists() else None
    )
    model.eval()

    all_preds = []
    all_targets = []

    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.numpy())

    class_names = [EMOTION_CLASSES[i] for i in range(settings.NUM_CLASSES)]
    
    print("\n--- Classification Report ---")
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    print(report)

    cm = confusion_matrix(all_targets, all_preds)
    plot_confusion_matrix(cm, class_names, save_path=cm_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Emotion ResNet-18")
    parser.add_argument("--weights_path", type=str, default="weights/resnet18_fer2013_best.pth")
    parser.add_argument("--csv_path", type=str, default="data/fer2013.csv")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--cm_output", type=str, default="confusion_matrix.png")
    args = parser.parse_args()

    evaluate_model(
        weights_path=args.weights_path,
        csv_path=args.csv_path,
        use_synthetic=args.synthetic,
        cm_output=args.cm_output
    )
