"""
Emotix AI - Baseline Convolutional Neural Network (CNN)
Designed as a clean, beginner-friendly baseline model to compare against
ResNet-18 Transfer Learning on the FER2013 facial expression dataset.

Architecture:
- 4 Convolutional Blocks: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d
- AdaptiveAvgPool2d((3, 3)) so it works seamlessly on both 48x48 and 224x224 inputs
- Regularized MLP Classifier Head with Dropout
"""

import torch
import torch.nn as nn


class BaselineEmotionCNN(nn.Module):
    """
    Lightweight 4-block CNN trained from scratch on FER2013.
    Used as the reference baseline before applying ResNet-18 transfer learning.
    """

    def __init__(self, num_classes: int = 7, dropout_rate: float = 0.4) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 -> 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4: 128 -> 256 channels
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw class logits of shape (batch_size, num_classes)."""
        x = self.features(x)
        return self.classifier(x)

    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Returns Softmax probabilities across the 7 facial expression classes."""
        return torch.softmax(self.forward(x), dim=1)
