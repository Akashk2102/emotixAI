"""
Emotix AI - FER2013 Dataset Loader
Supports loading from standard Kaggle fer2013.csv or image directory structures.
Includes a synthetic sample generator for rapid testing without downloading the full dataset.
"""

import os
from pathlib import Path
from typing import Optional, Callable, Tuple, List
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from config.settings import EMOTION_CLASSES


class FER2013Dataset(Dataset):
    """
    PyTorch Dataset for FER2013 (Facial Expression Recognition 2013).
    Images in FER2013 are 48x48 grayscale pixels with 7 emotion labels:
    0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Optional[Callable] = None
    ) -> None:
        self.images = images  # shape: (N, 48, 48)
        self.labels = labels  # shape: (N,)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        label = int(self.labels[idx])

        # Convert 2D grayscale numpy array to PIL Image (RGB mode)
        # ResNet-18 expects 3 channels to leverage ImageNet pretrained filters
        pil_img = Image.fromarray(img).convert("RGB")

        if self.transform:
            tensor_img = self.transform(pil_img)
        else:
            from torchvision import transforms
            tensor_img = transforms.ToTensor()(pil_img)

        return tensor_img, label


def load_fer2013_from_csv(
    csv_path: Path,
    split: str = "Training",
    transform: Optional[Callable] = None
) -> FER2013Dataset:
    """
    Loads FER2013 directly from Kaggle's standard fer2013.csv file.
    Args:
        csv_path: Path to fer2013.csv
        split: 'Training', 'PublicTest' (validation), or 'PrivateTest' (test)
    """
    print(f"[Dataset] Parsing {csv_path} for split: {split}...")
    df = pd.read_csv(csv_path)

    if "Usage" in df.columns:
        subset = df[df["Usage"] == split].reset_index(drop=True)
    else:
        # Fallback 80/20 train/val split if Usage column is absent
        train_len = int(len(df) * 0.8)
        subset = df.iloc[:train_len] if split == "Training" else df.iloc[train_len:]
        subset = subset.reset_index(drop=True)

    labels = subset["emotion"].values.astype(np.int64)
    
    # Fast pixel parsing: space-delimited string of 2304 integers (48 * 48)
    pixel_lists = [
        np.fromstring(pixels, sep=" ", dtype=np.uint8).reshape(48, 48)
        for pixels in subset["pixels"]
    ]
    images = np.stack(pixel_lists, axis=0)
    print(f"[Dataset] Loaded {len(images)} samples for {split} split.")

    return FER2013Dataset(images, labels, transform=transform)


def generate_synthetic_fer_data(num_samples: int = 140) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates synthetic facial pixel arrays for unit testing and fast demonstration
    without requiring a 300MB dataset download.
    """
    np.random.seed(42)
    images = np.random.randint(40, 220, size=(num_samples, 48, 48), dtype=np.uint8)
    # Balanced labels across 7 emotions
    labels = np.array([i % 7 for i in range(num_samples)], dtype=np.int64)
    return images, labels
