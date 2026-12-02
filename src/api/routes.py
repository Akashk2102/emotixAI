"""
Emotix AI - REST API Route Handlers
Implements endpoints for static image prediction, real-time webcam frame streaming,
and LangChain empathetic agent orchestration.
"""

import base64
import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Request, status
from typing import Dict, Any

from src.api.schemas import (
    ImagePredictionResponse,
    FramePredictionRequest,
    AgentChatRequest,
    AgentChatResponse,
    HealthResponse,
    LatencyBreakdown
)
from config.settings import settings

router = APIRouter(prefix="/api/v1")


def _decode_base64_image(base64_str: str) -> np.ndarray:
    """Decodes a base64 string (with or without data URI prefix) into a BGR numpy image."""
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",")[1]
        img_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image from buffer")
        return img
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image data: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """
    Health check and benchmark diagnostics endpoint.
    Verifies that the ResNet-18 model is resident in memory.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    model_loaded = pipeline is not None

    sample_ms = None
    if model_loaded:
        # Measure latency on dummy tensor to verify <100ms readiness
        import time, torch
        t0 = time.perf_counter()
        with torch.no_grad():
            dummy = torch.zeros((1, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE), device=pipeline.device)
            _ = pipeline.model(dummy)
        sample_ms = round((time.perf_counter() - t0) * 1000, 2)

    return HealthResponse(
        status="healthy" if model_loaded else "initializing",
        version="1.0.0",
        device=str(pipeline.device) if pipeline else "unknown",
        model_loaded=model_loaded,
        weights_path=str(settings.MODEL_WEIGHTS_PATH),
        target_latency_ms=settings.TARGET_INFERENCE_LATENCY_MS,
        sample_inference_ms=sample_ms
    )


@router.post("/predict/image", response_model=ImagePredictionResponse)
async def predict_image(
    request: Request,
    file: UploadFile = File(...)
) -> ImagePredictionResponse:
    """
    Upload an image file (JPEG, PNG, WEBP) to detect faces and predict emotions.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline:
        raise HTTPException(status_code=503, detail="Emotion inference pipeline not ready")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file format")

    result = pipeline.process_frame(image_bgr)
    return ImagePredictionResponse(
        success=True,
        faces_detected=result["faces_detected"],
        faces=result["faces"],
        latency_breakdown_ms=LatencyBreakdown(**result["latency_breakdown_ms"])
    )


@router.post("/predict/frame", response_model=ImagePredictionResponse)
async def predict_frame(
    request: Request,
    payload: FramePredictionRequest
) -> ImagePredictionResponse:
    """
    Ultra-low-latency endpoint designed for client-side webcam streaming via Base64.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    if not pipeline:
        raise HTTPException(status_code=503, detail="Emotion inference pipeline not ready")

    image_bgr = _decode_base64_image(payload.base64_image)
    result = pipeline.process_frame(image_bgr)

    return ImagePredictionResponse(
        success=True,
        faces_detected=result["faces_detected"],
        faces=result["faces"],
        latency_breakdown_ms=LatencyBreakdown(**result["latency_breakdown_ms"])
    )


@router.post("/agent/respond", response_model=AgentChatResponse)
async def agent_respond(
    request: Request,
    payload: AgentChatRequest
) -> AgentChatResponse:
    """
    LangChain Agentic Orchestration Endpoint:
    Connects detected emotion probabilities with empathetic conversational responses
    and wellness tools (grounding, celebration, reframing).
    """
    agent = getattr(request.app.state, "agent", None)
    pipeline = getattr(request.app.state, "pipeline", None)
    if not agent:
        raise HTTPException(status_code=503, detail="Agentic layer not ready")

    emotion = payload.dominant_emotion or "Neutral"
    confidence = payload.confidence if payload.confidence is not None else 0.5
    probabilities = payload.probabilities or {emotion: confidence}

    # Optional: If client supplied a new webcam frame, infer live emotion first
    if payload.base64_image and pipeline:
        try:
            frame_bgr = _decode_base64_image(payload.base64_image)
            frame_res = pipeline.process_frame(frame_bgr)
            if frame_res["faces"]:
                primary_face = frame_res["faces"][0]
                emotion = primary_face["dominant_emotion"]
                confidence = primary_face["confidence"]
                probabilities = primary_face["probabilities"]
        except Exception as e:
            print(f"[Emotix AI] Error processing inline frame: {e}")

    result = agent.orchestrate_response(
        user_input=payload.message,
        detected_emotion=emotion,
        confidence=confidence,
        probabilities=probabilities
    )

    return AgentChatResponse(
        success=True,
        reply=result["reply"],
        detected_emotion=result["detected_emotion"],
        confidence=result["confidence"],
        tool_triggered=result.get("tool_triggered"),
        tool_data=result.get("tool_data"),
        turns_count=result["turns_count"]
    )


@router.post("/agent/reset")
async def reset_agent_memory(request: Request) -> Dict[str, str]:
    """Resets agent conversation state."""
    agent = getattr(request.app.state, "agent", None)
    if agent:
        agent.reset_memory()
    return {"message": "Agent conversation memory cleared successfully."}
