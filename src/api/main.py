"""
Emotix AI - FastAPI Application Entrypoint
Implements lifespan model loading, static dashboard mounting, and CORS middleware.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from config.settings import settings
from src.model.architecture import build_emotion_model
from src.model.utils import generate_starter_weights_if_missing
from src.pipeline.face_detector import FaceDetector
from src.pipeline.emotion_classifier import EmotionInferencePipeline
from src.agent.emotional_agent import EmotionalAgent
from src.api.routes import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan Context Manager:
    -------------------------
    Crucial Performance Optimization:
    Loading the ResNet-18 model weights from disk takes ~400-500ms. By loading the model
    and FaceDetector once into RAM (and GPU VRAM if CUDA is available) during startup and
    executing a single warmup pass, subsequent inference requests take < 100ms!
    """
    print("=" * 65)
    print(" [Emotix AI] Initializing Real-Time Emotion Detection System")
    print("=" * 65)

    # 1. Determine compute device (CUDA GPU or CPU fallback)
    device = "cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu"
    print(f" [Emotix AI] Compute Target Device: {device.upper()}")

    # 2. Check for pre-trained weights or auto-generate starter transfer-learning weights
    weights_path = generate_starter_weights_if_missing(
        weights_path=settings.MODEL_WEIGHTS_PATH,
        num_classes=settings.NUM_CLASSES,
        device=device
    )

    # 3. Instantiate ResNet-18 and load weights
    print(f" [Emotix AI] Loading ResNet-18 model from: {weights_path}")
    model = build_emotion_model(
        num_classes=settings.NUM_CLASSES,
        pretrained=False,
        device=device,
        weights_path=str(weights_path)
    )

    # 4. Initialize OpenCV Face Detector
    print(" [Emotix AI] Initializing OpenCV Face Detector...")
    face_detector = FaceDetector(
        cascade_path=settings.FACE_CASCADE_PATH,
        min_size=settings.MIN_FACE_SIZE
    )

    # 5. Build Inference Pipeline and execute Warmup Pass
    print(" [Emotix AI] Priming Inference Pipeline (performing warmup forward pass)...")
    pipeline = EmotionInferencePipeline(
        model=model,
        face_detector=face_detector,
        device=device
    )

    # 6. Initialize LangChain Emotional Agent Layer
    print(" [Emotix AI] Initializing LangChain Agentic Layer...")
    agent = EmotionalAgent(
        api_key=settings.OPENAI_API_KEY,
        model_name=settings.OPENAI_MODEL,
        temperature=settings.LLM_TEMPERATURE
    )

    # Attach instances to application state for low-latency thread-safe access
    app.state.pipeline = pipeline
    app.state.agent = agent
    app.state.device = device

    print("=" * 65)
    print(f" [Emotix AI] Startup complete! Pipeline resident in memory. Latency budget: <{settings.TARGET_INFERENCE_LATENCY_MS}ms")
    print("=" * 65)

    yield

    # Shutdown / Cleanup
    print(" [Emotix AI] Shutting down application. Cleaning memory resources.")
    if hasattr(app.state, "pipeline"):
        del app.state.pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_app() -> FastAPI:
    """Factory function to construct the FastAPI application."""
    app = FastAPI(
        title="Emotix AI - Real-Time Emotion Detection System",
        description="ResNet-18 Computer Vision inference pipeline connected with LangChain Agentic Layer",
        version="1.0.0",
        lifespan=lifespan
    )

    # CORS configuration for cross-origin webcam streaming
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include REST API routes
    app.include_router(api_router)

    # Mount static assets (CSS, JS)
    static_dir = Path("static")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Serve interactive Web UI dashboard on root "/"
    @app.get("/")
    async def index():
        index_file = Path("static/index.html")
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": "Emotix AI API is operational. Visit /docs for OpenAPI specs."}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.ENVIRONMENT == "development"
    )
