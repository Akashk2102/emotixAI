"""
Emotix AI - Face Detection Pipeline (Haar Cascade & MediaPipe)
Extracts face bounding boxes and crops regions of interest (ROI) with margin expansion.
Handles poor illumination (CLAHE), multiple faces, and explicit no-face detection.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

from src.model.transforms import normalize_illumination_bgr


class FaceDetector:
    """
    Unified face detector supporting OpenCV Haar Cascade ("haar") and MediaPipe ("mediapipe").

    Features:
    - Illumination normalization via CLAHE before detection for dimly lit scenes
    - 15% bounding-box margin expansion so eyebrows and chin are preserved
    - Multi-face detection support
    - Explicit empty result (`[]`) when no face is found (unless fallback_full_image=True)
    """

    def __init__(
        self,
        backend: str = "haar",
        cascade_path: Optional[str] = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (40, 40),
        margin_percent: float = 0.15,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self.backend = backend.lower().strip()
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.margin_percent = margin_percent
        self.min_detection_confidence = min_detection_confidence

        self.classifier = None
        self.mp_detector = None

        if self.backend == "mediapipe":
            try:
                import mediapipe as mp
                if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                    self.mp_detector = mp.solutions.face_detection.FaceDetection(
                        model_selection=0,
                        min_detection_confidence=self.min_detection_confidence,
                    )
                else:
                    print("[FaceDetector] MediaPipe solutions API unavailable in this build; falling back to Haar Cascade.")
                    self.backend = "haar"
            except Exception as exc:
                print(f"[FaceDetector] Could not initialize MediaPipe ({exc}); falling back to Haar Cascade.")
                self.backend = "haar"

        if self.backend == "haar":
            if cascade_path and Path(cascade_path).exists():
                xml_file = cascade_path
            else:
                xml_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

            self.classifier = cv2.CascadeClassifier(xml_file)
            if self.classifier.empty():
                raise RuntimeError(f"Failed to load OpenCV face cascade from {xml_file}")
        elif self.backend != "mediapipe":
            raise ValueError(f"Unsupported face detector backend '{backend}'. Choose 'haar' or 'mediapipe'.")

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects face bounding boxes in an image.
        Args:
            image: Non-empty BGR or Grayscale numpy array.
        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty or invalid.")

        if self.backend == "mediapipe" and self.mp_detector is not None:
            enhanced = normalize_illumination_bgr(image)
            rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB) if len(enhanced.shape) == 3 else cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
            results = self.mp_detector.process(rgb)
            h_img, w_img = image.shape[:2]
            boxes: List[Tuple[int, int, int, int]] = []
            if results and results.detections:
                for det in results.detections:
                    rel = det.location_data.relative_bounding_box
                    x = max(0, int(rel.xmin * w_img))
                    y = max(0, int(rel.ymin * h_img))
                    w = max(1, int(rel.width * w_img))
                    h = max(1, int(rel.height * h_img))
                    boxes.append((x, y, w, h))
            return boxes

        # Haar Cascade detection with CLAHE + histogram equalization
        if len(image.shape) == 3:
            enhanced = normalize_illumination_bgr(image)
            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        else:
            gray = normalize_illumination_bgr(image)

        gray = cv2.equalizeHist(gray)

        assert self.classifier is not None
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def extract_face_rois(
        self,
        image: np.ndarray,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        fallback_full_image: bool = False,
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Crops face regions with added margin padding.
        Args:
            fallback_full_image: If False (default), returns [] when no face is detected
                so the caller can report a clear "no face detected" response.
        Returns:
            List of tuples: (cropped_face_bgr, (x, y, w, h))
        """
        if boxes is None:
            boxes = self.detect_faces(image)

        img_h, img_w = image.shape[:2]
        extracted: List[Tuple[np.ndarray, Tuple[int, int, int, int]]] = []

        if len(boxes) == 0:
            if fallback_full_image:
                extracted.append((image, (0, 0, img_w, img_h)))
            return extracted

        for (x, y, w, h) in boxes:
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
