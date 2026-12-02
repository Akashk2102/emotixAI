"""
Emotix AI - Image Preprocessing and Data Augmentation Transforms

Theoretical Background:
-----------------------
Augmentation is critical for achieving ~65% validation accuracy on FER2013:
1. RandomHorizontalFlip: Facial expressions of basic emotions (happy, sad, neutral, surprise)
   are bilateral and symmetric.
2. RandomRotation & Crop: Simulates camera angles, head pose tilt, and distance from sensor.
3. ColorJitter: Addresses variations in webcam illumination and contrast in real-time inference.
4. Normalization: Standard ImageNet mean and std align with pretrained ResNet-18 weights:
   mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
"""

from torchvision import transforms
from PIL import Image
import numpy as np
import torch


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Data augmentation pipeline for training ResNet-18 on FER2013.
    """
    return transforms.Compose([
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
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Deterministic, low-latency transform pipeline for validation and real-time production inference.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def prepare_pil_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """
    Utility to convert a PIL Image (RGB or Grayscale) into a normalized (1, 3, H, W) tensor.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    transform = get_inference_transforms(image_size=image_size)
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension -> (1, 3, 224, 224)


def prepare_cv2_image(cv2_image: np.ndarray, image_size: int = 224) -> torch.Tensor:
    """
    Utility to convert an OpenCV BGR image into a normalized (1, 3, H, W) PyTorch tensor.
    """
    # OpenCV uses BGR; convert to RGB PIL Image
    rgb_image = cv2_image[:, :, ::-1] if len(cv2_image.shape) == 3 else np.stack([cv2_image]*3, axis=-1)
    pil_image = Image.fromarray(rgb_image)
    return prepare_pil_image(pil_image, image_size=image_size)
