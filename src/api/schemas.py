"""
Emotix AI - Pydantic Request & Response Validation Schemas
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(..., description="Top-left X coordinate")
    y: int = Field(..., description="Top-left Y coordinate")
    w: int = Field(..., description="Width of bounding box")
    h: int = Field(..., description="Height of bounding box")


class LatencyBreakdown(BaseModel):
    detection: Optional[float] = Field(None, description="Face detection latency in ms")
    preprocessing: Optional[float] = Field(None, description="Image transformation latency in ms")
    inference: Optional[float] = Field(None, description="ResNet-18 forward pass latency in ms")
    postprocess: Optional[float] = Field(None, description="Softmax & ranking latency in ms")
    total: float = Field(..., description="End-to-end latency in ms")


class DetectedFaceEmotion(BaseModel):
    bounding_box: BoundingBox
    dominant_emotion: str = Field(..., description="Predicted top emotion class")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    emoji: str = Field(..., description="Visual emoji representation")
    probabilities: Dict[str, float] = Field(..., description="Full 7-class probability distribution")


class ImagePredictionResponse(BaseModel):
    success: bool = True
    faces_detected: int
    faces: List[DetectedFaceEmotion]
    latency_breakdown_ms: LatencyBreakdown


class FramePredictionRequest(BaseModel):
    base64_image: str = Field(..., description="Base64 encoded JPEG or PNG image frame from webcam")


class AgentChatRequest(BaseModel):
    message: str = Field(..., description="User chat query or response")
    dominant_emotion: Optional[str] = Field("Neutral", description="Current perceived emotion")
    confidence: Optional[float] = Field(0.5, description="Confidence of perceived emotion")
    probabilities: Optional[Dict[str, float]] = Field(default_factory=dict, description="Emotion probabilities")
    base64_image: Optional[str] = Field(None, description="Optional image frame to infer emotion on-the-fly")


class AgentChatResponse(BaseModel):
    success: bool = True
    reply: str
    detected_emotion: str
    confidence: float
    tool_triggered: Optional[str] = None
    tool_data: Optional[Dict[str, Any]] = None
    turns_count: int


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    device: str
    model_loaded: bool
    weights_path: str
    target_latency_ms: float
    sample_inference_ms: Optional[float] = None
