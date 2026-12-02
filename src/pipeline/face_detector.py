"""
Emotix AI - High Performance Face Detection Pipeline
Extracts face bounding boxes and crops regions of interest (ROI) with margin expansion.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional


class FaceDetector:
    """
    OpenCV Haar Cascade Face Detector optimized for real-time video frames and static images.
    Features:
    - Automatic cascade XML path resolution from cv2.data.haarcascades
    - Configurable margin padding around bounding boxes to capture eyebrows and chin
    - Minimum face size filtering to discard false positives
    - Fallback handling when face occupies full frame
    """

    def __init__(
        self,
        cascade_path: Optional[str] = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (40, 40),
        margin_percent: float = 0.15
    ) -> None:
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.margin_percent = margin_percent

        # Resolve cascade path (use OpenCV internal dataset or provided path)
        if cascade_path and Path(cascade_path).exists():
            xml_file = cascade_path
        else:
            xml_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.classifier = cv2.CascadeClassifier(xml_file)
        if self.classifier.empty():
            raise RuntimeError(f"Failed to load OpenCV face cascade from {xml_file}")

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect face bounding boxes in an image.
        Args:
            image: BGR or Grayscale numpy array.
        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Histogram equalization to enhance contrast in dim or overexposed scenes
        gray = cv2.equalizeHist(gray)

        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        return [tuple(box) for box in faces]

    def extract_face_rois(
        self,
        image: np.ndarray,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Crops face regions with added margin padding.
        Returns:
            List of tuples: (cropped_face_bgr, bounding_box)
        """
        if boxes is None:
            boxes = self.detect_faces(image)

        img_h, img_w = image.shape[:2]
        extracted: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []

        # Fallback: if no face detected in a small/square user image, treat entire image as face ROI
        if len(boxes) == 0:
            extracted.append((image, (0, 0, img_w, img_h)))
            return extracted

        for (x, y, w, h) in boxes:
            # Apply margin padding around detected face
            dw = int(w * self.margin_percent)
            dh = int(h * self.margin_percent)

            x1 = max(0, x - dw)
            y1 = max(0, y - dh)
            x2 = min(img_w, x + w + dw)
            y2 = min(img_h, y + h + dh)

            face_roi = image[y1:y2, x1:x2]
            if face_roi.size > 0:
                extracted.append((face_roi, (x, y, w, h)))

        return extracted
