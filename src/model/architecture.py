"""
Emotix AI - ResNet-18 Architecture for Facial Emotion Recognition (FER2013)

Theoretical Background:
-----------------------
1. Why ResNet-18?
   Deep networks suffer from the "degradation problem": as depth increases, accuracy saturates
   and then degrades rapidly. Residual networks (He et al., 2015) introduce identity shortcut
   connections that skip one or more layers:
       H(x) = F(x) + x
   This ensures that the gradient can flow directly backward through the identity mappings,
   effectively eliminating vanishing gradients and allowing efficient optimization.

2. Transfer Learning:
   Pretrained on ImageNet (1.28 million images, 1,000 classes), ResNet-18 has already learned
   universal visual primitives (Gabor-like edge detectors in early conv layers, facial contours
   and textures in mid layers). By retaining these pretrained convolutional features and replacing
   only the final classifier head, we can achieve ~65% validation accuracy on FER2013 with minimal
   overfitting—approaching human benchmark agreement (65-68%) on this noisy dataset.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from typing import Optional


class EmotionResNet18(nn.Module):
    """
    ResNet-18 adapted for 7-class Facial Emotion Recognition.
    
    Structure:
    - Backbone: Pretrained ResNet-18 feature extractor (conv1 through layer4 + avgpool)
    - Classifier: Custom multi-layer perceptron (MLP) head with Dropout and Batch Normalization
      specifically tuned to prevent overfitting on FER2013.
    """

    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout_rate: float = 0.35,
        freeze_backbone: bool = False
    ) -> None:
        super().__init__()
        
        # Load ResNet-18 backbone with ImageNet V1/V2 weights
        if pretrained:
            weights = ResNet18_Weights.DEFAULT
            self.backbone = resnet18(weights=weights)
        else:
            self.backbone = resnet18(weights=None)
            
        # Optional: Freeze early convolutional layers for feature extraction
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
                
        # In_features from ResNet-18 average pooling layer (512 features)
        in_features = self.backbone.fc.in_features
        
        # Custom Classification Head:
        # Dropout -> Linear(512 -> 256) -> BatchNorm -> ReLU -> Dropout -> Linear(256 -> num_classes)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch_size, 3, height, width).
               Even though FER2013 images are grayscale, repeating them into 3 channels
               allows direct utilization of ImageNet pretrained filters.
        Returns:
            Raw logits of shape (batch_size, num_classes).
        """
        return self.backbone(x)

    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass followed by Softmax activation to obtain normalized probabilities.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def build_emotion_model(
    num_classes: int = 7,
    pretrained: bool = True,
    device: str = "cpu",
    weights_path: Optional[str] = None
) -> EmotionResNet18:
    """
    Factory function to instantiate and prepare the EmotionResNet18 model.
    Loads checkpoint weights if available.
    """
    model = EmotionResNet18(num_classes=num_classes, pretrained=pretrained)
    
    if weights_path:
        checkpoint = torch.load(weights_path, map_location=device)
        # Support both state_dict directly or checkpoint dicts with 'model_state_dict'
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
            
    model.to(device)
    model.eval()  # Default to evaluation mode for inference safety
    return model
