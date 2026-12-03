"""
Pytest suite for FastAPI backend endpoints:
- GET /health
- POST /predict
- POST /predict/batch
- POST /api/v1/predict/frame
"""

import base64
import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.main import app


def _make_png_bytes(width: int = 120, height: int = 120) -> bytes:
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["sample_inference_ms"] is not None


def test_predict_rejects_invalid_image_file():
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 400


def test_predict_returns_422_when_no_face_detected():
    png_bytes = _make_png_bytes()
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("blank.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 422
        assert "No face detected" in resp.json()["detail"]


def test_predict_returns_expression_when_face_detected(monkeypatch):
    png_bytes = _make_png_bytes()
    with TestClient(app) as client:
        pipeline = app.state.pipeline
        monkeypatch.setattr(
            pipeline.face_detector,
            "detect_faces",
            lambda img: [(10, 10, 80, 80)],
        )

        resp = client.post(
            "/predict",
            files={"file": ("face.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["faces_detected"] == 1
        assert data["predicted_expression"] in {
            "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
        }
        assert len(data["probabilities"]) == 7
        assert abs(sum(data["probabilities"].values()) - 1.0) < 0.02


def test_predict_batch_handles_mixed_valid_and_invalid(monkeypatch):
    png_bytes = _make_png_bytes()
    with TestClient(app) as client:
        pipeline = app.state.pipeline
        monkeypatch.setattr(
            pipeline.face_detector,
            "detect_faces",
            lambda img: [(10, 10, 80, 80)],
        )

        resp = client.post(
            "/predict/batch",
            files=[
                ("files", ("good.png", png_bytes, "image/png")),
                ("files", ("bad.txt", b"invalid-data", "text/plain")),
            ],
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_images"] == 2
        assert data["processed_count"] == 1
        assert data["failed_count"] == 1
        assert data["results"][0]["success"] is True
        assert data["results"][1]["success"] is False


def test_webcam_frame_endpoint_handles_no_face_gracefully():
    png_bytes = _make_png_bytes()
    b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("utf-8")
    with TestClient(app) as client:
        resp = client.post("/api/v1/predict/frame", json={"base64_image": b64})
        assert resp.status_code == 200
        data = resp.json()
        assert data["faces_detected"] == 0
        assert data["faces"] == []
