# Emotix AI – Real-Time Facial Expression Classification System

**Emotix AI** is a modular computer vision system that detects faces in uploaded images or live webcam frames and classifies **visible facial expressions** into seven categories:

`Angry` • `Disgust` • `Fear` • `Happy` • `Sad` • `Surprise` • `Neutral`

> **Scope Note:** Emotix AI classifies observable facial expressions only — it does not claim to identify a person's internal emotional state.

---

## Tech Stack
- **Deep Learning & CV**: Python, PyTorch, Torchvision (`ResNet-18` + `BaselineEmotionCNN`), OpenCV (Haar Cascade + CLAHE), MediaPipe (optional backend), ONNX Runtime
- **Data & Evaluation**: NumPy, Pandas, Scikit-learn, Matplotlib
- **Backend & Testing**: FastAPI, Uvicorn, Pydantic, Pytest
- **Frontend**: React, TypeScript, Vite
- **Deployment**: Docker, NGINX, AWS EC2

---

## Project Layout
```
emotix-ai/
├── config/settings.py           # Type-safe config & 7 expression class mappings
├── src/
│   ├── model/
│   │   ├── baseline_cnn.py      # 4-block Baseline CNN (from scratch)
│   │   ├── architecture.py      # ResNet-18 transfer learning + model factory
│   │   ├── transforms.py        # Consistent train/eval preprocessing + CLAHE
│   │   └── utils.py             # Checkpoint save/load & starter initialization
│   ├── pipeline/
│   │   ├── face_detector.py     # Haar Cascade & MediaPipe face detection
│   │   └── emotion_classifier.py# Inference engine (PyTorch & ONNX Runtime)
│   └── api/
│       ├── main.py              # FastAPI app with Lifespan model preloading
│       ├── routes.py            # GET /health, POST /predict, POST /predict/batch
│       └── schemas.py           # Pydantic validation schemas
├── training/
│   ├── eda.py                   # FER2013 EDA, duplicates & leakage audit
│   ├── dataset.py               # Cleaning, deduplication & class imbalance utils
│   ├── train.py                 # Train Baseline CNN & ResNet-18 + loss curves
│   ├── evaluate.py              # Accuracy, Macro F1, confusion matrix & FPS
│   └── benchmark_onnx.py        # PyTorch vs. ONNX Runtime latency benchmark
├── frontend/                    # React + TypeScript + Vite web interface
├── tests/                       # Pytest suite (models, preprocessing, API)
├── deploy/                      # Dockerfile, docker-compose, NGINX, EC2 setup
└── docs/                        # Beginner-friendly deep dives & 15-stage guide
```

---

## Quickstart

### 1. Backend Setup
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Frontend Build (React + TypeScript)
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Run FastAPI Server
```bash
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
- Web UI: `http://localhost:8000/`
- OpenAPI Docs: `http://localhost:8000/docs`
- Required Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch`

---

## Training & Evaluation Workflow (FER2013)

1. **Acquire Dataset**: Download `fer2013.csv` from Kaggle and place it at `data/fer2013.csv`.
2. **Explore & Audit Data**:
   ```bash
   python training/eda.py --csv_path data/fer2013.csv
   ```
3. **Train & Compare Baseline CNN vs. ResNet-18** (with class-imbalance handling):
   ```bash
   python training/train.py --compare --csv_path data/fer2013.csv --epochs 20 --imbalance_strategy class_weights
   ```
4. **Evaluate Models & Confusion Matrix**:
   ```bash
   python training/evaluate.py --compare --csv_path data/fer2013.csv
   ```
5. **Benchmark ONNX Runtime** (optional):
   ```bash
   python training/benchmark_onnx.py
   ```
   *(Pass `--synthetic` to `eda.py`, `train.py`, or `evaluate.py` to test the pipelines end-to-end before downloading `fer2013.csv`.)*

---

## Testing
```bash
pytest -v
```

---

## Learning Guides
Start with [docs/06_REBUILD_CHALLENGE_GUIDE.md](docs/06_REBUILD_CHALLENGE_GUIDE.md) for the complete 15-stage beginner roadmap, plus:
1. [01 System Architecture](docs/01_SYSTEM_ARCHITECTURE.md)
2. [02 Model Training, Imbalance & FER2013 Guide](docs/02_MODEL_TRAINING_GUIDE.md)
3. [03 FastAPI Inference Engine](docs/03_FASTAPI_INFERENCE_ENGINE.md)
4. [04 LangChain Optional Extension](docs/04_LANGCHAIN_AGENTIC_LAYER.md)
5. [05 AWS EC2 & NGINX Deployment](docs/05_AWS_EC2_NGINX_DEPLOYMENT.md)
