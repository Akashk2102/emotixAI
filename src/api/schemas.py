"""
Emotix AI - Pydantic Request & Response Validation Schemas
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(..., description="Top-left X coordinate")
    y: int = Field(..., description="Top-left Y coordinate")
    w: int = Field(..., description="Width of bounding box")
    h: int = Field(..., description="Height of bounding box")


class LatencyBreakdown(BaseModel):
    detection: Optional[float] = Field(None, description="Face detection latency in ms")
    preprocessing: Optional[float] = Field(None, description="Image transformation latency in ms")
    inference: Optional[float] = Field(None, description="Model forward pass latency in ms")
    postprocess: Optional[float] = Field(None, description="Softmax & ranking latency in ms")
    total: float = Field(..., description="End-to-end latency in ms")


class DetectedFaceExpression(BaseModel):
    bounding_box: BoundingBox
    predicted_expression: str = Field(..., description="Predicted visible facial expression class")
    dominant_emotion: str = Field(..., description="Alias of predicted_expression")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    emoji: str = Field(..., description="Visual emoji representation")
    probabilities: Dict[str, float] = Field(..., description="Full 7-class probability distribution")


class ImagePredictionResponse(BaseModel):
    success: bool = True
    disclaimer: str = (
        "Classifies visible facial expressions into 7 categories; "
        "does not identify internal emotional states."
    )
    faces_detected: int
    predicted_expression: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    faces: List[DetectedFaceExpression]
    latency_breakdown_ms: LatencyBreakdown


class BatchImageItemResult(BaseModel):
    filename: str
    success: bool
    faces_detected: int = 0
    predicted_expression: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    faces: List[DetectedFaceExpression] = Field(default_factory=list)
    latency_breakdown_ms: Optional[LatencyBreakdown] = None
    error: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    success: bool = True
    total_images: int
    processed_count: int
    failed_count: int
    results: List[BatchImageItemResult]


class FramePredictionRequest(BaseModel):
    base64_image: str = Field(..., description="Base64 encoded JPEG or PNG image frame from webcam")


class AgentChatRequest(BaseModel):
    message: str = Field(..., description="User chat query or response")
    dominant_emotion: Optional[str] = Field("Neutral", description="Current detected expression")
    confidence: Optional[float] = Field(0.5, description="Confidence of detected expression")
    probabilities: Optional[Dict[str, float]] = Field(default_factory=dict)
    base64_image: Optional[str] = Field(None, description="Optional image frame to infer expression")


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
    version: str = "2.0.0"
    device: str
    runtime: str = "pytorch"
    model_type: str = "resnet18"
    face_detector_backend: str = "haar"
    model_loaded: bool
    weights_path: str
    target_latency_ms: float
    sample_inference_ms: Optional[float] = None
