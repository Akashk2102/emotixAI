"""
Emotix AI - Image Preprocessing and Data Augmentation Transforms

Consistency Note:
-----------------
FER2013 training images are 48x48 grayscale faces. During real-time webcam or
uploaded-image inference, inputs are BGR/RGB color photos. To keep training and
inference distributions consistent:
1. Both pipelines convert input faces to grayscale replicated across 3 channels
   (so ImageNet-pretrained ResNet-18 conv filters work while color/lighting tint
   bias is removed).
2. Both apply the exact same resize (`image_size`) and ImageNet normalization
   (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
"""

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Data augmentation pipeline for training on FER2013.
    Converts to 3-channel grayscale for consistency with inference.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.85, 1.0),
            ratio=(0.9, 1.1)
        ),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Deterministic preprocessing pipeline shared by validation, test, and API inference.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def normalize_illumination_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) to luminance
    so poorly illuminated faces remain legible without blowing out highlights.
    """
    if len(image_bgr.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image_bgr)

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def prepare_pil_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """
    Converts a PIL Image into a normalized (1, 3, H, W) tensor matching validation preprocessing.
    """
    transform = get_inference_transforms(image_size=image_size)
    tensor = transform(image)
    return tensor.unsqueeze(0)


def prepare_cv2_image(
    cv2_image: np.ndarray,
    image_size: int = 224,
    apply_clahe: bool = True
) -> torch.Tensor:
    """
    Converts an OpenCV BGR or Grayscale crop into a normalized (1, 3, H, W) PyTorch tensor.
    """
    processed = normalize_illumination_bgr(cv2_image) if apply_clahe else cv2_image
    if len(processed.shape) == 3:
        rgb_image = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    else:
        rgb_image = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    pil_image = Image.fromarray(rgb_image)
    return prepare_pil_image(pil_image, image_size=image_size)
