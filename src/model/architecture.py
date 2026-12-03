"""
Emotix AI - Neural Network Architectures for Facial Expression Classification
Includes:
1. BaselineEmotionCNN: Lightweight 4-block CNN trained from scratch.
2. EmotionResNet18: ImageNet-pretrained ResNet-18 fine-tuned for 7 facial expressions.
"""

from typing import Optional, Union
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from src.model.baseline_cnn import BaselineEmotionCNN


class EmotionResNet18(nn.Module):
    """
    ResNet-18 adapted for 7-class Facial Expression Classification.

    Structure:
    - Backbone: Pretrained ResNet-18 feature extractor (conv1 through layer4 + avgpool)
    - Classifier: Regularized MLP head (Dropout -> Linear -> BatchNorm -> ReLU -> Dropout -> Linear)
    """

    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout_rate: float = 0.35,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        if pretrained:
            weights = ResNet18_Weights.DEFAULT
            self.backbone = resnet18(weights=weights)
        else:
            self.backbone = resnet18(weights=None)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        in_features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape (batch_size, 3, height, width).
        Returns:
            Raw logits of shape (batch_size, num_classes).
        """
        return self.backbone(x)

    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass followed by Softmax probabilities."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def build_emotion_model(
    num_classes: int = 7,
    pretrained: bool = True,
    device: str = "cpu",
    weights_path: Optional[str] = None,
    model_type: str = "resnet18",
) -> Union[EmotionResNet18, BaselineEmotionCNN]:
    """
    Factory function to instantiate either EmotionResNet18 or BaselineEmotionCNN
    and optionally load a trained checkpoint.
    """
    model_key = model_type.lower().strip()
    if model_key == "baseline":
        model: Union[EmotionResNet18, BaselineEmotionCNN] = BaselineEmotionCNN(
            num_classes=num_classes
        )
    elif model_key == "resnet18":
        model = EmotionResNet18(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'resnet18' or 'baseline'.")

    if weights_path:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model
