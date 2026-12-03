"""
Emotix AI - Model Checkpoint and Utility Functions
Handles saving, loading, metadata extraction, and starter weights initialization.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from src.model.architecture import EmotionResNet18, BaselineEmotionCNN


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    val_accuracy: float,
    val_loss: float,
    filepath: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Saves a training checkpoint containing model weights, optimizer state,
    epoch progress, and validation metrics.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "val_accuracy": float(val_accuracy),
        "val_loss": float(val_loss),
        "metadata": metadata or {},
    }
    torch.save(state, filepath)
    print(f"Checkpoint saved successfully to: {filepath} (Val Acc: {val_accuracy:.4f})")


def load_checkpoint(
    filepath: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Loads checkpoint weights into a model and returns checkpoint metadata.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {filepath}")

    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer and checkpoint.get("optimizer_state_dict"):
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint

    model.load_state_dict(checkpoint)
    return {"model_state_dict": checkpoint}


def generate_starter_weights_if_missing(
    weights_path: Path,
    num_classes: int = 7,
    device: str = "cpu",
    model_type: str = "resnet18",
) -> Path:
    """
    Creates an untrained starter checkpoint if no checkpoint file exists on disk so
    the API server can boot and be tested structurally before full FER2013 training.
    Metadata explicitly records `trained_on_fer2013=False` and `val_accuracy=0.0`.
    """
    weights_path = Path(weights_path)
    if weights_path.exists():
        return weights_path

    print(f"[Emotix AI] No checkpoint found at {weights_path}. Initializing starter checkpoint...")
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    if model_type == "baseline":
        model: nn.Module = BaselineEmotionCNN(num_classes=num_classes)
    else:
        try:
            model = EmotionResNet18(num_classes=num_classes, pretrained=True)
        except Exception as e:
            print(f"[Emotix AI] Pretrained download unavailable ({e}). Using random initialization.")
            model = EmotionResNet18(num_classes=num_classes, pretrained=False)

    save_checkpoint(
        model=model,
        optimizer=None,
        epoch=0,
        val_accuracy=0.0,
        val_loss=0.0,
        filepath=weights_path,
        metadata={
            "model_type": model_type,
            "trained_on_fer2013": False,
            "note": "Untrained starter checkpoint for API smoke testing. Run training/train.py on FER2013 for real accuracy.",
        },
    )
    return weights_path


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
