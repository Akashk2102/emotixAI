"""
Pytest suite for preprocessing consistency, dataset cleaning, class weights, and face detection.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.model.transforms import (
    get_inference_transforms,
    get_train_transforms,
    normalize_illumination_bgr,
    prepare_cv2_image,
)
from src.pipeline.face_detector import FaceDetector
from training.dataset import (
    clean_fer2013_dataframe,
    compute_class_weights,
    generate_synthetic_fer_data,
)


def test_train_and_inference_transform_consistency():
    img = Image.fromarray(np.full((48, 48), 128, dtype=np.uint8), mode="L")
    train_tensor = get_train_transforms(224)(img)
    eval_tensor = get_inference_transforms(224)(img)

    assert train_tensor.shape == (3, 224, 224)
    assert eval_tensor.shape == (3, 224, 224)
    assert torch.isfinite(train_tensor).all()
    assert torch.isfinite(eval_tensor).all()


def test_prepare_cv2_image_handles_low_light_and_grayscale():
    dark_bgr = np.full((60, 60, 3), 12, dtype=np.uint8)
    dark_bgr[20:40, 20:40] = 35
    enhanced = normalize_illumination_bgr(dark_bgr)
    assert enhanced.shape == dark_bgr.shape

    tensor = prepare_cv2_image(dark_bgr, image_size=224, apply_clahe=True)
    assert tensor.shape == (1, 3, 224, 224)


def test_face_detector_no_face_returns_empty_by_default():
    detector = FaceDetector(backend="haar")
    blank = np.zeros((240, 320, 3), dtype=np.uint8)

    boxes = detector.detect_faces(blank)
    assert boxes == []

    rois = detector.extract_face_rois(blank, fallback_full_image=False)
    assert rois == []

    rois_fallback = detector.extract_face_rois(blank, fallback_full_image=True)
    assert len(rois_fallback) == 1


def test_face_detector_rejects_empty_image():
    detector = FaceDetector(backend="haar")
    with pytest.raises(ValueError):
        detector.detect_faces(np.array([], dtype=np.uint8))


def test_dataset_cleaning_removes_duplicates_and_corrupted():
    imgs, lbls = generate_synthetic_fer_data(num_samples=4)
    valid_pixels = " ".join(map(str, imgs[0].flatten().tolist()))
    blank_pixels = " ".join(["0"] * (48 * 48))

    df = pd.DataFrame([
        {"emotion": 3, "pixels": valid_pixels, "Usage": "Training"},
        {"emotion": 3, "pixels": valid_pixels, "Usage": "PublicTest"},  # cross-split duplicate
        {"emotion": 1, "pixels": blank_pixels, "Usage": "Training"},  # constant corrupted image
        {"emotion": 9, "pixels": valid_pixels, "Usage": "Training"},  # invalid label
        {"emotion": 2, "pixels": "1 2 3", "Usage": "Training"},       # malformed pixels
    ])

    clean_df, stats = clean_fer2013_dataframe(df)
    assert len(clean_df) == 1
    assert stats["duplicates_removed"] == 1
    assert stats["corrupted_constant_images"] == 1
    assert stats["invalid_labels"] == 1
    assert stats["malformed_pixels"] == 1


def test_compute_class_weights_balances_minority_classes():
    labels = np.array([0, 0, 0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
    weights = compute_class_weights(labels, num_classes=7)
    assert weights.shape == (7,)
    assert weights[1] > weights[0]
