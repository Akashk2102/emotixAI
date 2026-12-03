"""
Emotix AI - Facial Expression Inference Pipeline
Implements low-latency batch inference, probability distribution generation,
PyTorch or ONNX Runtime execution, and per-stage latency profiling.
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import torch

from config.settings import EMOTION_CLASSES, EMOTION_EMOJIS, settings
from src.model.transforms import prepare_cv2_image
from src.pipeline.face_detector import FaceDetector


class EmotionInferencePipeline:
    """
    End-to-end facial expression classification engine combining face detection
    and a trained CNN (ResNet-18 or Baseline CNN, via PyTorch or ONNX Runtime).
    """

    def __init__(
        self,
        model: Optional[torch.nn.Module] = None,
        face_detector: Optional[FaceDetector] = None,
        device: str = "cpu",
        image_size: int = settings.IMAGE_SIZE,
        onnx_path: Optional[Path] = None,
        use_onnx: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.image_size = image_size
        self.face_detector = face_detector or FaceDetector(backend=settings.FACE_DETECTOR_BACKEND)
        self.use_onnx = False
        self.ort_session = None
        self.model = None

        if use_onnx and onnx_path and Path(onnx_path).exists():
            import onnxruntime as ort
            self.ort_session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self.use_onnx = True
        elif model is not None:
            self.model = model.to(self.device)
            self.model.eval()
        else:
            raise ValueError("Either a PyTorch model or a valid ONNX model path must be provided.")

        self._warmup()

    def _run_model(self, batch_tensor: torch.Tensor) -> np.ndarray:
        """Executes forward pass using either ONNX Runtime or PyTorch (eval + no_grad)."""
        if self.use_onnx and self.ort_session is not None:
            logits = self.ort_session.run(["logits"], {"input": batch_tensor.cpu().numpy()})[0]
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        assert self.model is not None
        with torch.no_grad():
            logits = self.model(batch_tensor.to(self.device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def _warmup(self) -> None:
        """Executes a single dummy forward pass at startup to prime memory allocators."""
        dummy_input = torch.zeros((1, 3, self.image_size, self.image_size), dtype=torch.float32)
        _ = self._run_model(dummy_input)

    def predict_face_roi(self, face_bgr: np.ndarray) -> Dict[str, Any]:
        """Predicts visible facial expression for an already-cropped face ROI."""
        start_time = time.perf_counter()

        tensor = prepare_cv2_image(face_bgr, image_size=self.image_size)
        preprocess_time = (time.perf_counter() - start_time) * 1000

        infer_start = time.perf_counter()
        probs = self._run_model(tensor)[0]
        inference_time = (time.perf_counter() - infer_start) * 1000

        post_start = time.perf_counter()
        dominant_idx = int(np.argmax(probs))
        expression = EMOTION_CLASSES[dominant_idx]
        confidence = float(probs[dominant_idx])
        distribution = {EMOTION_CLASSES[i]: round(float(probs[i]), 4) for i in range(len(EMOTION_CLASSES))}
        postprocess_time = (time.perf_counter() - post_start) * 1000
        total_time = (time.perf_counter() - start_time) * 1000

        return {
            "predicted_expression": expression,
            "dominant_emotion": expression,
            "confidence": round(confidence, 4),
            "emoji": EMOTION_EMOJIS.get(expression, "😐"),
            "probabilities": distribution,
            "latency_breakdown_ms": {
                "detection": 0.0,
                "preprocessing": round(preprocess_time, 2),
                "inference": round(inference_time, 2),
                "postprocess": round(postprocess_time, 2),
                "total": round(total_time, 2),
            },
        }

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        fallback_full_image: bool = False,
    ) -> Dict[str, Any]:
        """
        Full pipeline for a complete frame or uploaded image:
        1. Detects face bounding boxes (returns empty list if none found unless fallback enabled).
        2. Preprocesses and batches all detected face crops.
        3. Runs vectorized forward inference.
        4. Returns bounding boxes, visible expression labels, confidence, and latency breakdown.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Invalid or empty image buffer.")

        pipeline_start = time.perf_counter()

        det_start = time.perf_counter()
        face_rois = self.face_detector.extract_face_rois(
            frame_bgr, fallback_full_image=fallback_full_image
        )
        detection_time = (time.perf_counter() - det_start) * 1000

        if not face_rois:
            total_time = (time.perf_counter() - pipeline_start) * 1000
            return {
                "faces_detected": 0,
                "faces": [],
                "latency_breakdown_ms": {
                    "detection": round(detection_time, 2),
                    "preprocessing": 0.0,
                    "inference": 0.0,
                    "postprocess": 0.0,
                    "total": round(total_time, 2),
                },
            }

        prep_start = time.perf_counter()
        tensors = [
            prepare_cv2_image(crop, image_size=self.image_size)
            for crop, _ in face_rois
        ]
        batch_tensor = torch.cat(tensors, dim=0)
        prep_time = (time.perf_counter() - prep_start) * 1000

        infer_start = time.perf_counter()
        probs_batch = self._run_model(batch_tensor)
        inference_time = (time.perf_counter() - infer_start) * 1000

        post_start = time.perf_counter()
        faces_results = []
        for i, (_, (x, y, w, h)) in enumerate(face_rois):
            probs = probs_batch[i]
            top_idx = int(np.argmax(probs))
            expression = EMOTION_CLASSES[top_idx]
            confidence = float(probs[top_idx])

            distribution = {
                EMOTION_CLASSES[idx]: round(float(probs[idx]), 4)
                for idx in range(len(EMOTION_CLASSES))
            }

            faces_results.append({
                "bounding_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                "predicted_expression": expression,
                "dominant_emotion": expression,
                "confidence": round(confidence, 4),
                "emoji": EMOTION_EMOJIS.get(expression, "😐"),
                "probabilities": distribution,
            })

        postprocess_time = (time.perf_counter() - post_start) * 1000
        total_latency = (time.perf_counter() - pipeline_start) * 1000

        return {
            "faces_detected": len(faces_results),
            "faces": faces_results,
            "latency_breakdown_ms": {
                "detection": round(detection_time, 2),
                "preprocessing": round(prep_time, 2),
                "inference": round(inference_time, 2),
                "postprocess": round(postprocess_time, 2),
                "total": round(total_latency, 2),
            },
        }
