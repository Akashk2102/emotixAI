"""
Emotix AI - FastAPI Application Entrypoint
Implements lifespan model loading, React/static frontend serving, and CORS middleware.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config.settings import settings
from src.agent.emotional_agent import EmotionalAgent
from src.api.routes import root_router, v1_router
from src.model.architecture import build_emotion_model
from src.model.utils import generate_starter_weights_if_missing
from src.pipeline.emotion_classifier import EmotionInferencePipeline
from src.pipeline.face_detector import FaceDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads the model and face detector once during startup and executes a warmup
    forward pass so inference runs in evaluation mode with torch.no_grad().
    """
    print("=" * 65)
    print(" [Emotix AI] Initializing Facial Expression Classification System")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu"
    print(f" [Emotix AI] Compute Target Device: {device.upper()}")

    use_onnx = settings.USE_ONNX and settings.ONNX_MODEL_PATH.exists()
    model = None
    if not use_onnx:
        weights_path = generate_starter_weights_if_missing(
            weights_path=settings.MODEL_WEIGHTS_PATH,
            num_classes=settings.NUM_CLASSES,
            device=device,
            model_type=settings.MODEL_TYPE,
        )
        print(f" [Emotix AI] Loading {settings.MODEL_TYPE} model from: {weights_path}")
        model = build_emotion_model(
            num_classes=settings.NUM_CLASSES,
            pretrained=False,
            device=device,
            weights_path=str(weights_path),
            model_type=settings.MODEL_TYPE,
        )
    else:
        print(f" [Emotix AI] Loading ONNX Runtime model from: {settings.ONNX_MODEL_PATH}")

    face_detector = FaceDetector(
        backend=settings.FACE_DETECTOR_BACKEND,
        cascade_path=settings.FACE_CASCADE_PATH,
        min_size=settings.MIN_FACE_SIZE,
    )

    image_size = 48 if settings.MODEL_TYPE == "baseline" else settings.IMAGE_SIZE
    pipeline = EmotionInferencePipeline(
        model=model,
        face_detector=face_detector,
        device=device,
        image_size=image_size,
        onnx_path=settings.ONNX_MODEL_PATH,
        use_onnx=use_onnx,
    )

    agent = EmotionalAgent(
        api_key=settings.OPENAI_API_KEY,
        model_name=settings.OPENAI_MODEL,
        temperature=settings.LLM_TEMPERATURE,
    )

    app.state.pipeline = pipeline
    app.state.agent = agent
    app.state.device = device

    print("=" * 65)
    print(" [Emotix AI] Startup complete! Inference pipeline resident in memory.")
    print("=" * 65)

    yield

    print(" [Emotix AI] Shutting down application. Cleaning memory resources.")
    if hasattr(app.state, "pipeline"):
        del app.state.pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_app() -> FastAPI:
    """Factory function to construct the FastAPI application."""
    app = FastAPI(
        title="Emotix AI - Real-Time Facial Expression Classification System",
        description=(
            "Classifies visible facial expressions into 7 categories "
            "(Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(root_router)
    app.include_router(v1_router)

    # Prefer built React + TypeScript frontend if available, else fallback to static/
    react_dist = Path("frontend/dist")
    static_dir = Path("static")

    if react_dist.exists() and (react_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(react_dist / "assets")), name="react-assets")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def index():
        react_index = react_dist / "index.html"
        if react_index.exists():
            return FileResponse(react_index)
        fallback_index = static_dir / "index.html"
        if fallback_index.exists():
            return FileResponse(fallback_index)
        return {"message": "Emotix AI API is operational. Visit /docs for OpenAPI specs."}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.ENVIRONMENT == "development",
    )
