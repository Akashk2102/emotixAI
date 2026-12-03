"""
Emotix AI - Model Evaluation, Latency & Baseline vs. ResNet-18 Comparison
Reports real measured metrics only:
- Accuracy, Macro Precision, Macro Recall, Macro F1-score, Weighted F1-score
- Per-class Precision, Recall, F1-score, Support
- Normalized Confusion Matrix image
- Single-image inference latency (ms) and theoretical FPS

Usage:
    python training/evaluate.py --model resnet18 --csv_path data/fer2013.csv
    python training/evaluate.py --compare --synthetic
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from config.settings import EMOTION_CLASSES, settings
from src.model.architecture import build_emotion_model
from src.model.transforms import get_inference_transforms
from training.dataset import (
    FER2013Dataset,
    generate_synthetic_fer_data,
    load_fer2013_splits,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, save_path: Path) -> None:
    """Plots and saves a normalized confusion matrix."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
    cm_norm = cm.astype("float") / row_sums

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Expression Label",
        xlabel="Predicted Expression Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_norm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm_norm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
    print(f"[Emotix AI] Confusion matrix saved -> {save_path}")


@torch.no_grad()
def benchmark_model_latency(model: torch.nn.Module, image_size: int, device: str, runs: int = 30) -> Dict[str, float]:
    """Measures warm single-frame inference latency and theoretical max FPS."""
    model.eval()
    dummy = torch.zeros((1, 3, image_size, image_size), device=device)
    for _ in range(5):
        _ = model(dummy)

    latencies_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(dummy)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_inference_ms": round(mean_ms, 2),
        "p95_inference_ms": round(p95_ms, 2),
        "theoretical_fps": round(fps, 1),
    }


@torch.no_grad()
def evaluate_model(
    model_type: str = "resnet18",
    weights_path: Optional[str] = None,
    csv_path: Optional[str] = "data/fer2013.csv",
    use_synthetic: bool = False,
    output_dir: str = "outputs/metrics",
) -> Dict:
    """Evaluates a trained model checkpoint on PrivateTest (or synthetic test set)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = Path(weights_path or f"weights/{model_type}_fer2013_best.pth")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = 48 if model_type == "baseline" else settings.IMAGE_SIZE
    val_tf = get_inference_transforms(image_size=image_size)

    if use_synthetic or not csv_path or not Path(csv_path).exists():
        print(f"[Emotix AI] Evaluating {model_type} on synthetic test samples.")
        test_imgs, test_lbls = generate_synthetic_fer_data(num_samples=140, imbalanced=True)
        test_ds = FER2013Dataset(test_imgs, test_lbls, transform=val_tf)
        data_source = "synthetic"
    else:
        _, _, test_ds, _ = load_fer2013_splits(
            Path(csv_path), train_transform=val_tf, eval_transform=val_tf, deduplicate=True
        )
        data_source = str(csv_path)

    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_emotion_model(
        num_classes=settings.NUM_CLASSES,
        pretrained=False,
        device=device,
        weights_path=str(ckpt) if ckpt.exists() else None,
        model_type=model_type,
    )
    model.eval()

    all_preds: List[int] = []
    all_targets: List[int] = []
    for images, labels in test_loader:
        outputs = model(images.to(device))
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.tolist())

    class_names = [EMOTION_CLASSES[i] for i in range(settings.NUM_CLASSES)]
    acc = float(accuracy_score(all_targets, all_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    report_dict = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4, zero_division=0
    )

    cm = confusion_matrix(all_targets, all_preds, labels=list(range(settings.NUM_CLASSES)))
    cm_path = out_dir / f"{model_type}_confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, f"Confusion Matrix ({model_type} | {data_source})", cm_path)

    latency = benchmark_model_latency(model, image_size=image_size, device=device)

    summary = {
        "model_type": model_type,
        "checkpoint": str(ckpt),
        "checkpoint_exists": ckpt.exists(),
        "data_source": data_source,
        "test_samples": len(test_ds),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "latency": latency,
        "per_class": {name: report_dict[name] for name in class_names},
        "confusion_matrix_path": str(cm_path),
    }

    with open(out_dir / f"{model_type}_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Evaluation Report: {model_type.upper()} ===")
    print(report_text)
    print(f"Accuracy: {acc:.2%} | Macro F1: {macro_f1:.2%} | Latency: {latency['mean_inference_ms']} ms ({latency['theoretical_fps']} FPS)")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Facial Expression Models")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "baseline"])
    parser.add_argument("--compare", action="store_true", help="Evaluate and compare both baseline and resnet18")
    parser.add_argument("--weights_path", type=str, default=None)
    parser.add_argument("--csv_path", type=str, default="data/fer2013.csv")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/metrics")
    args = parser.parse_args()

    if args.compare:
        b = evaluate_model("baseline", csv_path=args.csv_path, use_synthetic=args.synthetic, output_dir=args.output_dir)
        r = evaluate_model("resnet18", csv_path=args.csv_path, use_synthetic=args.synthetic, output_dir=args.output_dir)
        comparison = {"baseline": b, "resnet18": r}
        with open(Path(args.output_dir) / "model_comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)
        print("\n=== Baseline CNN vs. ResNet-18 Comparison ===")
        print(f"Baseline CNN -> Acc: {b['accuracy']:.2%} | Macro F1: {b['macro_f1']:.2%} | Latency: {b['latency']['mean_inference_ms']} ms")
        print(f"ResNet-18    -> Acc: {r['accuracy']:.2%} | Macro F1: {r['macro_f1']:.2%} | Latency: {r['latency']['mean_inference_ms']} ms")
    else:
        evaluate_model(
            model_type=args.model,
            weights_path=args.weights_path,
            csv_path=args.csv_path,
            use_synthetic=args.synthetic,
            output_dir=args.output_dir,
        )
