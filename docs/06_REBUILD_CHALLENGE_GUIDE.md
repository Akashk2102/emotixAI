# Emotix AI – Complete Self-Guided Rebuild Curriculum

This curriculum is designed so you can recreate **Emotix AI** completely from scratch, line-by-line, mastering:
- **PyTorch & Transfer Learning**
- **Computer Vision & Face Cropping**
- **FastAPI Lifespan Latency Engineering**
- **LangChain Agentic Orchestration**
- **Docker & AWS Cloud Production Deployment**

---

## 🎯 Milestone 1: ResNet-18 Model Architecture & Checkpoints

### 💡 Core Concept:
Why train a custom CNN from scratch when you can leverage 1.28 million images of feature extraction from ImageNet? In this milestone, you take PyTorch's `resnet18`, preserve its residual feature backbone, and graft a custom regularized emotion head.

### 🔨 Your Action Steps:
1. Create `src/model/architecture.py`:
   - Import `torch.nn as nn` and `torchvision.models.resnet18`.
   - Instantiate `resnet18(weights=ResNet18_Weights.DEFAULT)`.
   - Replace `model.fc` with a sequence: `Dropout(0.35) -> Linear(512, 256) -> BatchNorm1d(256) -> ReLU() -> Dropout(0.25) -> Linear(256, 7)`.
2. Create `src/model/transforms.py`:
   - Implement `get_train_transforms` with `RandomHorizontalFlip` and `RandomRotation`.
   - Implement `get_inference_transforms` with deterministic `Resize` and standard ImageNet normalization.

### 🧪 Self-Test Verification:
Run this quick script to verify your architecture produces 7 logits from a dummy face tensor:
```bash
python -c "import torch; from src.model.architecture import build_emotion_model; m = build_emotion_model(); x = torch.randn(1, 3, 224, 224); print('Output logits shape:', m(x).shape)"
# Expected Output: Output logits shape: torch.Size([1, 7])
```

---

## 🎯 Milestone 2: Dataset Loader & Training Loop on FER2013

### 💡 Core Concept:
FER2013 images are 48x48 single-channel grayscale strings stored in a CSV file. You must parse these pixels into 2D matrices, convert them to 3 channels for ResNet-18, and implement a training loop with **Label Smoothing (0.1)** to handle subjective emotion annotations.

### 🔨 Your Action Steps:
1. Create `training/dataset.py`:
   - Subclass `torch.utils.data.Dataset`.
   - Read `data/fer2013.csv` with pandas and unpack the `'pixels'` string using `np.fromstring(..., sep=' ')`.
   - Replicate grayscale pixels into 3-channel PIL images via `.convert('RGB')`.
2. Create `training/train.py`:
   - Setup `nn.CrossEntropyLoss(label_smoothing=0.1)`.
   - Use `torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)`.
   - Setup `CosineAnnealingLR` scheduler.
   - Implement train/eval loops saving the highest validation accuracy checkpoint to `weights/resnet18_fer2013_best.pth`.

### 🧪 Self-Test Verification:
Test the training pipeline instantly on synthetic data:
```bash
python training/train.py --synthetic --epochs 2
```

---

## 🎯 Milestone 3: OpenCV Face Detection & Bounding Box Pipeline

### 💡 Core Concept:
A raw camera frame is full of background noise. You must locate the face, apply a 15% margin so facial expression edges aren't cut off, and crop the region-of-interest (ROI).

### 🔨 Your Action Steps:
1. Create `src/pipeline/face_detector.py`:
   - Load `haarcascade_frontalface_default.xml` from `cv2.data.haarcascades`.
   - Convert frame to grayscale and apply `cv2.equalizeHist()`.
   - Detect faces with `detectMultiScale(scaleFactor=1.1, minNeighbors=5)`.
   - Expand bounding boxes by 15% margin before slicing `image[y1:y2, x1:x2]`.

### 🧪 Self-Test Verification:
Verify face detection on a blank canvas:
```bash
python -c "import numpy as np; from src.pipeline.face_detector import FaceDetector; fd = FaceDetector(); dummy = np.zeros((480, 640, 3), dtype=np.uint8); print('Detected boxes:', len(fd.detect_faces(dummy)))"
```

---

## 🎯 Milestone 4: FastAPI Inference Engine & Sub-100ms Optimization

### 💡 Core Concept:
Learn why naive machine learning APIs are slow (~500ms) and how the **FastAPI Lifespan** pattern keeps models preloaded in memory, eliminating per-request disk reads.

### 🔨 Your Action Steps:
1. Create `src/api/main.py`:
   - Write `@asynccontextmanager async def lifespan(app: FastAPI)`:
     - Load ResNet-18 weights into RAM once.
     - Instantiate `EmotionInferencePipeline`.
     - Perform a dummy warmup pass `_ = model(torch.zeros((1, 3, 224, 224)))`.
     - Attach `app.state.pipeline = pipeline`.
2. Create `src/api/routes.py`:
   - Implement `GET /api/v1/health`.
   - Implement `POST /api/v1/predict/frame` (accepting Base64 from the client webcam).

### 🧪 Self-Test Verification:
Start the server and check health latency:
```bash
python -m uvicorn src.api.main:app --port 8000
# In a separate terminal:
curl http://localhost:8000/api/v1/health
```

---

## 🎯 Milestone 5: LangChain Agentic Layer & Wellness Tools

### 💡 Core Concept:
Connect computer vision predictions to conversational reasoning. If the model detects high `Fear` or `Sadness`, the agent intercepts the response and provides grounding tools before resuming dialogue.

### 🔨 Your Action Steps:
1. Create `src/agent/tools.py`:
   - Implement `run_grounding_exercise(technique='5-4-3-2-1')`.
   - Implement `run_grounding_exercise(technique='box-breathing')`.
   - Implement `run_celebration_booster()`.
2. Create `src/agent/emotional_agent.py`:
   - Implement multi-step orchestration:
     - Check emotion probabilities and user message intent.
     - Trigger appropriate therapeutic tool if emotional distress or excitement is detected.
     - Maintain stateful chat history across dialogue turns.
     - Provide fallback empathetic generation if no external OpenAI API key is supplied.

### 🧪 Self-Test Verification:
```bash
python -c "from src.agent.emotional_agent import EmotionalAgent; a = EmotionalAgent(); res = a.orchestrate_response('I feel so overwhelmed', 'Fear', 0.85, {'Fear': 0.85}); print('Tool:', res['tool_triggered']); print('Reply:', res['reply'][:80])"
```

---

## 🎯 Milestone 6: Docker Containerization & AWS EC2 Deployment

### 💡 Core Concept:
Package your solution into reproducible Docker containers and deploy behind an NGINX reverse proxy on an AWS EC2 instance.

### 🔨 Your Action Steps:
1. Build `deploy/Dockerfile` with `python:3.10-slim` and PyTorch CPU wheel.
2. Configure `deploy/nginx.conf` with rate limiting (`limit_req_zone rate=30r/s`).
3. Setup `deploy/docker-compose.yml` linking the API with NGINX.
4. Launch on an AWS EC2 `t3.medium` instance.

### 🧪 Self-Test Verification:
```bash
docker compose -f deploy/docker-compose.yml up -d --build
docker ps
```
