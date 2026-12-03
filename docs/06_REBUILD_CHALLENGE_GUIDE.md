# Emotix AI – Complete 15-Stage Beginner Rebuild Guide

Follow these 15 sequential stages to rebuild **Emotix AI – Real-Time Facial Expression Classification System** from fundamentals and verify each stage before moving on.

---

## Stage 1: Python & Environment Setup
- **Concept**: Isolate dependencies in a virtual environment so package versions stay reproducible.
- **Files**: `requirements.txt`, `.env.example`, `config/settings.py`
- **Commands**:
  ```bash
  python -m venv venv
  .\venv\Scripts\activate      # Windows (or: source venv/bin/activate)
  pip install -r requirements.txt
  ```
- **Verify**: `python -c "import torch, cv2, fastapi, pytest; print('Environment ready!')"`

## Stage 2: Dataset Acquisition (FER2013)
- **Concept**: Acquire `fer2013.csv` legitimately from Kaggle and understand its 48x48 grayscale pixel format and 7 expression labels.
- **Commands**:
  ```bash
  pip install kaggle
  kaggle datasets download -d deadskull7/fer2013
  # Extract fer2013.csv into data/fer2013.csv
  ```

## Stage 3: Dataset Exploration & Leakage Audit
- **Concept**: Inspect class counts, missing/corrupted rows, and cross-split duplicates before training.
- **Files**: `training/eda.py`, `training/dataset.py`
- **Commands**:
  ```bash
  python training/eda.py --csv_path data/fer2013.csv
  # Or test pipeline without downloading the CSV:
  python training/eda.py --synthetic
  ```
- **Expected Output**: `outputs/eda/class_distribution.png`, `outputs/eda/sample_grid.png`, and `outputs/eda/eda_summary.json`.

## Stage 4: Image Preprocessing
- **Concept**: Keep training and inference transforms identical (grayscale -> 3ch, resize, ImageNet mean/std normalization, CLAHE for dim lighting, and training augmentations).
- **Files**: `src/model/transforms.py`
- **Verify**: `pytest tests/test_preprocessing.py -k transform`

## Stage 5: Face Detection (Haar Cascade / MediaPipe)
- **Concept**: Locate faces, expand bounding boxes by 15%, handle multiple faces, and return `[]` when no face is found.
- **Files**: `src/pipeline/face_detector.py`
- **Verify**: `pytest tests/test_preprocessing.py -k face_detector`

## Stage 6: Baseline CNN Development
- **Concept**: Build a 4-block CNN from scratch as a reference point.
- **Files**: `src/model/baseline_cnn.py`
- **Commands**: `python training/train.py --model baseline --csv_path data/fer2013.csv --epochs 15`

## Stage 7: ResNet-18 Transfer Learning & Class Imbalance Handling
- **Concept**: Fine-tune pretrained ResNet-18 with a custom 7-class head and inverse class weights (`--imbalance_strategy class_weights` or `weighted_sampler`).
- **Files**: `src/model/architecture.py`, `training/train.py`
- **Commands**:
  ```bash
  python training/train.py --compare --csv_path data/fer2013.csv --epochs 20
  # Quick pipeline verification with synthetic data:
  python training/train.py --compare --synthetic --epochs 2
  ```

## Stage 8: Model Evaluation
- **Concept**: Measure Accuracy, Precision, Recall, Macro F1-score, per-class metrics, confusion matrix, loss curves, and latency/FPS (never fabricate metrics).
- **Files**: `training/evaluate.py`
- **Commands**: `python training/evaluate.py --compare --csv_path data/fer2013.csv`

## Stage 9: Model Saving, Loading & ONNX Benchmark
- **Concept**: Save checkpoints (`save_checkpoint`) and optionally export to ONNX Runtime and measure latency before vs. after.
- **Files**: `src/model/utils.py`, `training/benchmark_onnx.py`
- **Commands**: `python training/benchmark_onnx.py`

## Stage 10: FastAPI Backend
- **Concept**: Load the model once in `lifespan`, run in `model.eval()` + `torch.no_grad()`, keep inference in `src/pipeline/emotion_classifier.py`, and expose `/health`, `/predict`, and `/predict/batch`.
- **Files**: `src/api/main.py`, `src/api/routes.py`, `src/api/schemas.py`
- **Commands**: `python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload`

## Stage 11: React + TypeScript Frontend
- **Concept**: Build a clean UI for image upload, confidence/probability bars, bounding boxes, loading spinners, and error handling.
- **Files**: `frontend/src/App.tsx`, `frontend/src/types.ts`, `frontend/src/index.css`
- **Commands**:
  ```bash
  cd frontend
  npm install
  npm run build
  ```

## Stage 12: Real-Time Webcam Integration
- **Concept**: Stream browser `<video>` frames through `<canvas>` to `/api/v1/predict/frame` and measure live round-trip FPS.
- **Verify**: Start backend (`uvicorn src.api.main:app --port 8000`) and open `http://localhost:8000/`.

## Stage 13: Docker Setup
- **Concept**: Package the built React frontend, Python backend, and NGINX proxy into reproducible containers.
- **Files**: `deploy/Dockerfile`, `deploy/docker-compose.yml`, `deploy/nginx.conf`
- **Commands**: `docker compose -f deploy/docker-compose.yml up -d --build`

## Stage 14: AWS EC2 Deployment
- **Concept**: Provision an Ubuntu EC2 instance, open ports 22/80/443, and run `deploy/aws_setup.sh`.
- **Files**: `deploy/aws_setup.sh`, `docs/05_AWS_EC2_NGINX_DEPLOYMENT.md`

## Stage 15: Automated Testing & Documentation
- **Concept**: Verify model shapes, preprocessing, missing/invalid-image handling, and API routes automatically with `pytest`.
- **Files**: `tests/test_models.py`, `tests/test_preprocessing.py`, `tests/test_api.py`
- **Commands**: `pytest -v`
