"""
Emotix AI - Emotion Inference Pipeline
Implements low-latency batch inference, probability distribution generation,
and execution profiling (sub-100ms target).
"""

import time
import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Any, Tuple, Optional
from config.settings import EMOTION_CLASSES, EMOTION_EMOJIS, settings
from src.model.architecture import EmotionResNet18
from src.model.transforms import prepare_cv2_image, prepare_pil_image
from src.pipeline.face_detector import FaceDetector


class EmotionInferencePipeline:
    """
    End-to-end emotion inference engine combining face detection and ResNet-18 classification.
    Optimized for sub-100ms latency through:
    1. Preloaded model resident in memory (avoiding 400-500ms disk load per request).
    2. One-time warmup forward pass at startup.
    3. torch.no_grad() context disabling autograd graph tracking.
    4. Batch processing of multiple detected faces in a single matrix forward pass.
    """

    def __init__(
        self,
        model: EmotionResNet18,
        face_detector: Optional[FaceDetector] = None,
        device: str = "cpu"
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()  # Set to inference mode (freezes BatchNorm & Dropout)
        self.face_detector = face_detector or FaceDetector()

        # Perform startup warmup to initialize PyTorch memory allocators
        self._warmup()

    def _warmup(self) -> None:
        """
        Executes a dummy forward pass during application startup to prime PyTorch
        allocators, reducing first-request cold-start latency from ~500ms to <100ms.
        """
        with torch.no_grad():
            dummy_input = torch.zeros((1, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE), device=self.device)
            _ = self.model(dummy_input)

    @torch.no_grad()
    def predict_face_roi(self, face_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Predicts emotion for an already cropped face region.
        Returns:
            Dictionary with dominant_emotion, confidence, emoji, and full probability distribution.
        """
        start_time = time.perf_counter()
        
        # 1. Preprocessing (< 5 ms)
        tensor = prepare_cv2_image(face_bgr, image_size=settings.IMAGE_SIZE).to(self.device)
        preprocess_time = (time.perf_counter() - start_time) * 1000

        # 2. ResNet-18 Forward Pass (< 30-50 ms on CPU, < 10 ms on GPU)
        infer_start = time.perf_counter()
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        inference_time = (time.perf_counter() - infer_start) * 1000

        # 3. Post-processing (< 1 ms)
        post_start = time.perf_counter()
        dominant_idx = int(np.argmax(probs))
        dominant_emotion = EMOTION_CLASSES[dominant_idx]
        dominant_confidence = float(probs[dominant_idx])

        distribution = {
            EMOTION_CLASSES[i]: float(probs[i])
            for i in range(len(EMOTION_CLASSES))
        }
        postprocess_time = (time.perf_counter() - post_start) * 1000
        total_time = (time.perf_counter() - start_time) * 1000

        return {
            "dominant_emotion": dominant_emotion,
            "confidence": dominant_confidence,
            "emoji": EMOTION_EMOJIS.get(dominant_emotion, "😐"),
            "probabilities": distribution,
            "latency_breakdown_ms": {
                "preprocess": round(preprocess_time, 2),
                "inference": round(inference_time, 2),
                "postprocess": round(postprocess_time, 2),
                "total": round(total_time, 2)
            }
        }

    @torch.no_grad()
    def process_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Full pipeline for a complete frame / uploaded image:
        1. Detects face bounding boxes.
        2. Batches extracted face crops.
        3. Evaluates emotion classification in a single vectorized forward pass.
        4. Returns all detected faces with bounding boxes and emotion metrics.
        """
        pipeline_start = time.perf_counter()

        # Step 1: Detect face bounding boxes
        det_start = time.perf_counter()
        face_rois = self.face_detector.extract_face_rois(frame_bgr)
        detection_time = (time.perf_counter() - det_start) * 1000

        if not face_rois:
            return {
                "faces_detected": 0,
                "faces": [],
                "total_latency_ms": round((time.perf_counter() - pipeline_start) * 1000, 2)
            }

        # Step 2: Batch prepare tensors
        prep_start = time.perf_counter()
        tensors = [
            prepare_cv2_image(crop, image_size=settings.IMAGE_SIZE)
            for crop, _ in face_rois
        ]
        batch_tensor = torch.cat(tensors, dim=0).to(self.device)
        prep_time = (time.perf_counter() - prep_start) * 1000

        # Step 3: Vectorized Batch Forward Pass
        infer_start = time.perf_counter()
        logits = self.model(batch_tensor)
        probs_batch = torch.softmax(logits, dim=1).cpu().numpy()
        inference_time = (time.perf_counter() - infer_start) * 1000

        # Step 4: Map predictions to bounding boxes
        faces_results = []
        for i, (_, (x, y, w, h)) in enumerate(face_rois):
            probs = probs_batch[i]
            top_idx = int(np.argmax(probs))
            dominant_emotion = EMOTION_CLASSES[top_idx]
            confidence = float(probs[top_idx])

            distribution = {
                EMOTION_CLASSES[idx]: float(probs[idx])
                for idx in range(len(EMOTION_CLASSES))
            }

            faces_results.append({
                "bounding_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                "dominant_emotion": dominant_emotion,
                "confidence": round(confidence, 4),
                "emoji": EMOTION_EMOJIS.get(dominant_emotion, "😐"),
                "probabilities": {k: round(v, 4) for k, v in distribution.items()}
            })

        total_latency = (time.perf_counter() - pipeline_start) * 1000

        return {
            "faces_detected": len(faces_results),
            "faces": faces_results,
            "latency_breakdown_ms": {
                "detection": round(detection_time, 2),
                "preprocessing": round(prep_time, 2),
                "inference": round(inference_time, 2),
                "total": round(total_latency, 2)
            }
        }
