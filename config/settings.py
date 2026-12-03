"""
Emotix AI - Central Configuration & Environment Settings
Defines type-safe configuration using Pydantic Settings and standard FER2013 expression labels.

Note: Emotix AI classifies visible facial expressions into seven categories —
it does not claim to identify a person's actual internal emotional state.
"""

from pathlib import Path
from typing import Dict, Tuple
from pydantic_settings import BaseSettings, SettingsConfigDict


# Standard FER2013 Facial Expression Class Index Mapping
EMOTION_CLASSES: Dict[int, str] = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# Expression Display Emojis
EMOTION_EMOJIS: Dict[str, str] = {
    "Angry": "😡",
    "Disgust": "🤢",
    "Fear": "😨",
    "Happy": "😊",
    "Sad": "😢",
    "Surprise": "😲",
    "Neutral": "😐",
}

# Color palette for bounding boxes and UI rendering (BGR format for OpenCV compatibility)
EMOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Angry": (0, 0, 220),        # Red
    "Disgust": (34, 139, 34),    # Forest Green
    "Fear": (128, 0, 128),       # Purple
    "Happy": (0, 200, 0),        # Green
    "Sad": (205, 90, 106),       # Slate Blue
    "Surprise": (0, 215, 255),   # Gold/Yellow
    "Neutral": (169, 169, 169),  # Gray
}


class Settings(BaseSettings):
    """
    Application-wide settings loaded from environment variables and .env file.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # Deep Learning Model Settings
    MODEL_TYPE: str = "resnet18"  # "resnet18" or "baseline"
    MODEL_WEIGHTS_PATH: Path = Path("weights/resnet18_fer2013_best.pth")
    ONNX_MODEL_PATH: Path = Path("weights/resnet18_fer2013.onnx")
    USE_ONNX: bool = False
    DEVICE: str = "cpu"  # Will auto-detect CUDA if available or fallback
    NUM_CLASSES: int = 7
    IMAGE_SIZE: int = 224  # Standard ResNet-18 input resolution
    CONFIDENCE_THRESHOLD: float = 0.35

    # Face Detector Settings ("haar" or "mediapipe")
    FACE_DETECTOR_BACKEND: str = "haar"
    FACE_CASCADE_PATH: str = "haarcascade_frontalface_default.xml"
    MIN_FACE_SIZE: Tuple[int, int] = (40, 40)

    # LangChain & LLM Agent (optional extension)
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.7

    # Benchmark & Performance Targets
    TARGET_INFERENCE_LATENCY_MS: float = 100.0


# Singleton settings instance
settings = Settings()
