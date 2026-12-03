"""
Emotix AI - FER2013 Dataset Loader, Cleaning & Class Imbalance Utilities
Supports:
- Loading from Kaggle's `fer2013.csv` (Training / PublicTest / PrivateTest splits)
- Detecting and filtering missing, malformed, or constant-intensity (corrupted) images
- Removing exact pixel duplicates across splits to prevent data leakage
- Computing inverse-frequency class weights and WeightedRandomSampler for imbalanced training
- Generating synthetic data for unit tests and fast pipeline smoke tests
"""

import hashlib
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


EXPECTED_PIXELS = 48 * 48  # 2304


class FER2013Dataset(Dataset):
    """
    PyTorch Dataset for FER2013 (Facial Expression Recognition 2013).
    Images are 48x48 grayscale arrays mapped to 7 visible expression classes:
    0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Optional[Callable] = None,
    ) -> None:
        self.images = images  # shape: (N, 48, 48), uint8
        self.labels = labels  # shape: (N,), int64
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx]
        label = int(self.labels[idx])

        # Convert 2D grayscale numpy array to RGB PIL Image for consistency with ResNet-18
        pil_img = Image.fromarray(img).convert("RGB")

        if self.transform:
            tensor_img = self.transform(pil_img)
        else:
            from torchvision import transforms
            tensor_img = transforms.ToTensor()(pil_img)

        return tensor_img, label


def _parse_pixel_row(pixel_str: object) -> Optional[np.ndarray]:
    """Parses a space-separated 48x48 pixel string; returns None if missing/malformed."""
    if not isinstance(pixel_str, str) or not pixel_str.strip():
        return None
    arr = np.fromstring(pixel_str, sep=" ", dtype=np.int32)
    if arr.size != EXPECTED_PIXELS:
        return None
    if np.any((arr < 0) | (arr > 255)):
        return None
    return arr.astype(np.uint8).reshape(48, 48)


def _hash_image(img: np.ndarray) -> str:
    """Computes an exact MD5 hash of the 48x48 image bytes to detect duplicates."""
    return hashlib.md5(img.tobytes()).hexdigest()


def clean_fer2013_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Cleans a FER2013 DataFrame to remove:
    - Missing/invalid labels (outside 0..6)
    - Malformed pixel rows (!= 2304 values)
    - Corrupted/blank images (pixel standard deviation == 0)
    - Duplicate images (preventing train/val/test data leakage)
    """
    stats = {
        "raw_rows": int(len(df)),
        "invalid_labels": 0,
        "malformed_pixels": 0,
        "corrupted_constant_images": 0,
        "duplicates_removed": 0,
        "clean_rows": 0,
    }

    # Ensure deterministic split priority so Training is preserved before Val/Test
    if "Usage" in df.columns:
        priority_map = {"Training": 0, "PublicTest": 1, "PrivateTest": 2}
        df = df.copy()
        df["_split_prio"] = df["Usage"].map(lambda u: priority_map.get(str(u), 3))
        df = df.sort_values("_split_prio").drop(columns=["_split_prio"])

    valid_records = []
    seen_hashes = set()

    for _, row in df.iterrows():
        try:
            label = int(row["emotion"])
        except (ValueError, TypeError, KeyError):
            stats["invalid_labels"] += 1
            continue

        if label < 0 or label > 6:
            stats["invalid_labels"] += 1
            continue

        img = _parse_pixel_row(row.get("pixels"))
        if img is None:
            stats["malformed_pixels"] += 1
            continue

        if float(img.std()) < 1e-3:
            stats["corrupted_constant_images"] += 1
            continue

        img_hash = _hash_image(img)
        if img_hash in seen_hashes:
            stats["duplicates_removed"] += 1
            continue
        seen_hashes.add(img_hash)

        valid_records.append({
            "emotion": label,
            "image": img,
            "Usage": row.get("Usage", "Training"),
        })

    clean_df = pd.DataFrame(valid_records)
    stats["clean_rows"] = int(len(clean_df))
    return clean_df, stats


def load_fer2013_splits(
    csv_path: Path,
    train_transform: Optional[Callable] = None,
    eval_transform: Optional[Callable] = None,
    deduplicate: bool = True,
) -> Tuple[FER2013Dataset, FER2013Dataset, FER2013Dataset, Dict[str, int]]:
    """
    Loads FER2013 CSV into leakage-free (train, val, test) datasets.
    Uses Usage='Training', 'PublicTest' (val), 'PrivateTest' (test) when present,
    or falls back to a stratified 70/15/15 split.
    """
    df = pd.read_csv(csv_path)

    if deduplicate:
        clean_df, stats = clean_fer2013_dataframe(df)
    else:
        records = []
        for _, row in df.iterrows():
            img = _parse_pixel_row(row.get("pixels"))
            if img is not None:
                records.append({
                    "emotion": int(row["emotion"]),
                    "image": img,
                    "Usage": row.get("Usage", "Training"),
                })
        clean_df = pd.DataFrame(records)
        stats = {"raw_rows": int(len(df)), "clean_rows": int(len(clean_df))}

    if "Usage" in clean_df.columns and set(clean_df["Usage"]).issuperset({"Training", "PublicTest", "PrivateTest"}):
        train_df = clean_df[clean_df["Usage"] == "Training"]
        val_df = clean_df[clean_df["Usage"] == "PublicTest"]
        test_df = clean_df[clean_df["Usage"] == "PrivateTest"]
    else:
        from sklearn.model_selection import train_test_split
        train_df, temp_df = train_test_split(
            clean_df, test_size=0.30, stratify=clean_df["emotion"], random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, stratify=temp_df["emotion"], random_state=42
        )

    def _to_dataset(sub: pd.DataFrame, tf: Optional[Callable]) -> FER2013Dataset:
        imgs = np.stack(sub["image"].values, axis=0)
        lbls = sub["emotion"].values.astype(np.int64)
        return FER2013Dataset(imgs, lbls, transform=tf)

    return (
        _to_dataset(train_df, train_transform),
        _to_dataset(val_df, eval_transform),
        _to_dataset(test_df, eval_transform),
        stats,
    )


def load_fer2013_from_csv(
    csv_path: Path,
    split: str = "Training",
    transform: Optional[Callable] = None,
) -> FER2013Dataset:
    """
    Loads a single FER2013 split directly from Kaggle's fer2013.csv.
    """
    print(f"[Dataset] Parsing {csv_path} for split: {split}...")
    df = pd.read_csv(csv_path)

    if "Usage" in df.columns:
        subset = df[df["Usage"] == split].reset_index(drop=True)
    else:
        train_len = int(len(df) * 0.8)
        subset = df.iloc[:train_len] if split == "Training" else df.iloc[train_len:]
        subset = subset.reset_index(drop=True)

    labels = subset["emotion"].values.astype(np.int64)
    pixel_lists = [
        np.fromstring(pixels, sep=" ", dtype=np.uint8).reshape(48, 48)
        for pixels in subset["pixels"]
    ]
    images = np.stack(pixel_lists, axis=0)
    print(f"[Dataset] Loaded {len(images)} samples for {split} split.")
    return FER2013Dataset(images, labels, transform=transform)


def compute_class_weights(labels: np.ndarray, num_classes: int = 7) -> torch.Tensor:
    """
    Computes inverse-frequency balanced class weights:
        w_c = N / (K * N_c)
    Useful for nn.CrossEntropyLoss(weight=...) on imbalanced datasets like FER2013
    where 'Disgust' has far fewer samples than 'Happy'.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(len(labels))
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def create_weighted_sampler(labels: np.ndarray, num_classes: int = 7) -> WeightedRandomSampler:
    """
    Creates a PyTorch WeightedRandomSampler that oversamples minority classes
    so each training batch sees roughly balanced facial expressions.
    """
    class_weights = compute_class_weights(labels, num_classes=num_classes).numpy()
    sample_weights = np.array([class_weights[int(lbl)] for lbl in labels], dtype=np.float64)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(labels),
        replacement=True,
    )


def generate_synthetic_fer_data(
    num_samples: int = 140,
    imbalanced: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates synthetic 48x48 facial-like arrays for unit testing and pipeline verification.
    """
    rng = np.random.default_rng(42)
    images = rng.integers(40, 220, size=(num_samples, 48, 48), dtype=np.uint8)
    if imbalanced:
        probs = [0.14, 0.03, 0.14, 0.28, 0.16, 0.10, 0.15]
        labels = rng.choice(7, size=num_samples, p=probs).astype(np.int64)
    else:
        labels = np.array([i % 7 for i in range(num_samples)], dtype=np.int64)
    return images, labels
