"""
Emotix AI - REST API Route Handlers
Exposes:
- GET  /health               (and /api/v1/health)
- POST /predict              (and /api/v1/predict/image)
- POST /predict/batch        (and /api/v1/predict/batch)
- POST /api/v1/predict/frame (webcam frame Base64 inference)
- POST /api/v1/agent/respond & /api/v1/agent/reset
"""

import base64
from typing import Dict, List
import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status

from config.settings import settings
from src.api.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    BatchImageItemResult,
    BatchPredictionResponse,
    FramePredictionRequest,
    HealthResponse,
    ImagePredictionResponse,
    LatencyBreakdown,
)

root_router = APIRouter()
v1_router = APIRouter(prefix="/api/v1")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _decode_base64_image(base64_str: str) -> np.ndarray:
    """Decodes a base64 string (with or without data URI prefix) into a BGR numpy image."""
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(base64_str, validate=True)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("Failed to decode image buffer")
        return img
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image data: {exc}",
        )


async def _decode_upload_file(file: UploadFile) -> np.ndarray:
    """Validates and decodes an uploaded image file into a BGR numpy array."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported media type '{file.content_type}'. Please upload a valid image file (JPEG, PNG, WEBP).",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Could not decode pixels.",
        )
    return image_bgr


def _build_prediction_response(result: Dict, require_face: bool = True) -> ImagePredictionResponse:
    """Formats pipeline output and rejects missing-face inputs when require_face=True."""
    faces = result["faces"]
    if require_face and result["faces_detected"] == 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No face detected in the image. Please provide an image with a clearly visible face.",
        )

    primary = faces[0] if faces else None
    return ImagePredictionResponse(
        success=True,
        faces_detected=result["faces_detected"],
        predicted_expression=primary["predicted_expression"] if primary else None,
        confidence=primary["confidence"] if primary else None,
        probabilities=primary["probabilities"] if primary else {},
        faces=faces,
        latency_breakdown_ms=LatencyBreakdown(**result["latency_breakdown_ms"]),
    )


@root_router.get("/health", response_model=HealthResponse, tags=["Health"])
@v1_router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(request: Request) -> HealthResponse:
    """
    Health check and diagnostics endpoint.
    Verifies that the inference pipeline and model are loaded in memory.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    model_loaded = pipeline is not None

    sample_ms = None
    if model_loaded:
        import time
        import torch
        t0 = time.perf_counter()
        dummy = torch.zeros((1, 3, pipeline.image_size, pipeline.image_size), dtype=torch.float32)
        _ = pipeline._run_model(dummy)
        sample_ms = round((time.perf_counter() - t0) * 1000, 2)

    return HealthResponse(
        status="healthy" if model_loaded else "initializing",
        version="2.0.0",
        device=str(pipeline.device) if pipeline else "unknown",
        runtime="onnxruntime" if (pipeline and pipeline.use_onnx) else "pytorch",
        model_type=settings.MODEL_TYPE,
        face_detector_backend=pipeline.face_detector.backend if pipeline else settings.FACE_DETECTOR_BACKEND,
        model_loaded=model_loaded,
        weights_path=str(settings.ONNX_MODEL_PATH if (pipeline and pipeline.use_onnx) else settings.MODEL_WEIGHTS_PATH),
        target_latency_ms=settings.TARGET_INFERENCE_LATENCY_MS,
        sample_inference_ms=sample_ms,
    )


@root_router.post("/predict", response_model=ImagePredictionResponse, tags=["Inference"])
@v1_router.post("/predict/image", response_model=ImagePredictionResponse, tags=["Inference"])
async def predict_image(
    request: Request,
    file: UploadFile = File(...),
    require_face: bool = Query(True, description="If true, returns 422 when no face is detected."),
) -> ImagePredictionResponse:
    """
    Accepts an uploaded image (JPEG, PNG, WEBP), validates it, detects faces,
    preprocesses crops consistently with training, and returns predicted visible
    facial expressions + 7-class probabilities.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline:
        raise HTTPException(status_code=503, detail="Facial expression inference pipeline not ready.")

    image_bgr = await _decode_upload_file(file)
    result = pipeline.process_frame(image_bgr, fallback_full_image=False)
    return _build_prediction_response(result, require_face=require_face)


@root_router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
@v1_router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
async def predict_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    require_face: bool = Query(True, description="Require at least one detected face per image."),
) -> BatchPredictionResponse:
    """
    Accepts multiple uploaded images and runs facial expression classification on each,
    returning per-image predictions and clear per-image error messages for invalid or face-less images.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline:
        raise HTTPException(status_code=503, detail="Facial expression inference pipeline not ready.")

    if not files:
        raise HTTPException(status_code=400, detail="At least one image file must be provided.")

    results: List[BatchImageItemResult] = []
    processed = 0
    failed = 0

    for file in files:
        fname = file.filename or "unnamed"
        try:
            image_bgr = await _decode_upload_file(file)
            res = pipeline.process_frame(image_bgr, fallback_full_image=False)

            if require_face and res["faces_detected"] == 0:
                failed += 1
                results.append(
                    BatchImageItemResult(
                        filename=fname,
                        success=False,
                        faces_detected=0,
                        latency_breakdown_ms=LatencyBreakdown(**res["latency_breakdown_ms"]),
                        error="No face detected in image.",
                    )
                )
                continue

            primary = res["faces"][0] if res["faces"] else None
            processed += 1
            results.append(
                BatchImageItemResult(
                    filename=fname,
                    success=True,
                    faces_detected=res["faces_detected"],
                    predicted_expression=primary["predicted_expression"] if primary else None,
                    confidence=primary["confidence"] if primary else None,
                    probabilities=primary["probabilities"] if primary else {},
                    faces=res["faces"],
                    latency_breakdown_ms=LatencyBreakdown(**res["latency_breakdown_ms"]),
                )
            )
        except HTTPException as exc:
            failed += 1
            results.append(
                BatchImageItemResult(filename=fname, success=False, error=str(exc.detail))
            )
        except Exception as exc:
            failed += 1
            results.append(
                BatchImageItemResult(filename=fname, success=False, error=f"Processing failed: {exc}")
            )

    return BatchPredictionResponse(
        success=failed == 0,
        total_images=len(files),
        processed_count=processed,
        failed_count=failed,
        results=results,
    )


@v1_router.post("/predict/frame", response_model=ImagePredictionResponse, tags=["Webcam"])
async def predict_frame(
    request: Request,
    payload: FramePredictionRequest,
) -> ImagePredictionResponse:
    """
    Low-latency endpoint for real-time webcam streaming via Base64.
    Returns faces_detected=0 cleanly if no face is visible in the current frame.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline:
        raise HTTPException(status_code=503, detail="Facial expression inference pipeline not ready.")

    image_bgr = _decode_base64_image(payload.base64_image)
    result = pipeline.process_frame(image_bgr, fallback_full_image=False)
    return _build_prediction_response(result, require_face=False)


@v1_router.post("/agent/respond", response_model=AgentChatResponse, tags=["Agent"])
async def agent_respond(
    request: Request,
    payload: AgentChatRequest,
) -> AgentChatResponse:
    """
    Optional LangChain orchestration endpoint connecting visible facial expression
    predictions with contextual responses.
    """
    agent = getattr(request.app.state, "agent", None)
    pipeline = getattr(request.app.state, "pipeline", None)
    if not agent:
        raise HTTPException(status_code=503, detail="Agentic layer not ready.")

    emotion = payload.dominant_emotion or "Neutral"
    confidence = payload.confidence if payload.confidence is not None else 0.5
    probabilities = payload.probabilities or {emotion: confidence}

    if payload.base64_image and pipeline:
        try:
            frame_bgr = _decode_base64_image(payload.base64_image)
            frame_res = pipeline.process_frame(frame_bgr, fallback_full_image=False)
            if frame_res["faces"]:
                primary_face = frame_res["faces"][0]
                emotion = primary_face["predicted_expression"]
                confidence = primary_face["confidence"]
                probabilities = primary_face["probabilities"]
        except Exception as exc:
            print(f"[Emotix AI] Error processing inline frame: {exc}")

    result = agent.orchestrate_response(
        user_input=payload.message,
        detected_emotion=emotion,
        confidence=confidence,
        probabilities=probabilities,
    )

    return AgentChatResponse(
        success=True,
        reply=result["reply"],
        detected_emotion=result["detected_emotion"],
        confidence=result["confidence"],
        tool_triggered=result.get("tool_triggered"),
        tool_data=result.get("tool_data"),
        turns_count=result["turns_count"],
    )


@v1_router.post("/agent/reset", tags=["Agent"])
async def reset_agent_memory(request: Request) -> Dict[str, str]:
    """Resets agent conversation state."""
    agent = getattr(request.app.state, "agent", None)
    if agent:
        agent.reset_memory()
    return {"message": "Agent conversation memory cleared successfully."}
