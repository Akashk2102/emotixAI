# Emotix AI – Real-Time Emotion Detection System

<p align="center">
  <strong>High-Performance Computer Vision & Empathetic Agentic AI</strong><br>
  <em>Python • PyTorch • ResNet-18 • FastAPI • LangChain • AWS EC2 • NGINX</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangChain-Agentic-blue?logo=chainlink&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Model-ResNet--18-orange" alt="ResNet-18">
  <img src="https://img.shields.io/badge/Accuracy-~65%25_FER2013-brightgreen" alt="Accuracy">
  <img src="https://img.shields.io/badge/Latency-%3C100ms-success" alt="Latency">
  <img src="https://img.shields.io/badge/Deploy-AWS_EC2_%2B_NGINX-232F3E?logo=amazon-aws&logoColor=white" alt="AWS EC2">
</p>

---

## 🌟 Executive Summary

**Emotix AI** is a production-grade, real-time facial emotion recognition and agentic conversational system:
- **ResNet-18 CNN on FER2013**: Fine-tuned via transfer learning with custom regularized classification head, achieving **~65% validation accuracy** (human benchmark agreement is 65-68%) through extensive data augmentation and label smoothing.
- **Sub-100ms Modular FastAPI REST API**: Reduced inference latency from **~500 ms to below 100 ms** by loading model weights into memory during application lifespan startup and executing warmup passes.
- **LangChain Agentic Orchestration**: Bridges computer vision with conversational intelligence, dynamically evaluating perceived emotional states (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) and triggering therapeutic wellness tools (5-4-3-2-1 Sensory Grounding, Box Breathing, Joy Savoring).
- **AWS EC2 Production Stack**: Hardened with Docker Compose and NGINX reverse proxy with rate limiting, SSL termination readiness, and client IP forwarding.

---

## ⚡ Quickstart: Run in 3 Commands

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/your-username/emotix-ai.git
cd emotix-ai
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
```bash
cp .env.example .env
# Emotix AI works 100% offline out-of-the-box!
# To use OpenAI with LangChain, add your key to .env:
# OPENAI_API_KEY=sk-...
```

### 3. Launch the Server
```bash
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser to:
- **Interactive Webcam Dashboard**: `http://localhost:8000/`
- **Interactive OpenAPI Documentation**: `http://localhost:8000/docs`

---

## 🏗️ System Architecture

```
[ Webcam / Client Frame ] ---> [ NGINX Reverse Proxy ]
                                        |
                                        v
                    +---------------------------------------+
                    |        FastAPI Engine (Port 8000)     |
                    |  (Lifespan: ResNet-18 Pre-Resident)   |
                    +-------------------+-------------------+
                                        |
                   +--------------------+--------------------+
                   |                                         |
                   v                                         v
        [ OpenCV Haar Detector ]                  [ LangChain Agentic Layer ]
                   |                                         |
                   v                                         v
        [ Margin Crop (15%) ]                    [ Emotion Context Injection ]
                   |                                         |
                   v                                         v
        [ ResNet-18 CNN (224x224) ]               [ Wellness Tools Trigger ]
                   |                              - 5-4-3-2-1 Sensory Grounding
                   v                              - Box Breathing (4-4-4-4)
        [ 7 Emotion Probabilities ]               - Joy Savoring Booster
                   |                                         |
                   +-------------------> <-------------------+
                                         |
                                         v
                          [ Attuned Empathetic Response ]
```

---

## 🚀 Performance & Latency Benchmarks

| Pipeline Stage | Naive Script Latency | Emotix Lifespan Latency | Optimization Mechanism |
| :--- | :--- | :--- | :--- |
| **Model Weight Loading** | ~400 – 450 ms | **0.0 ms** | Preloaded once into RAM/VRAM at startup |
| **Face Detection (Haar)** | ~25 ms | **12 – 18 ms** | Histogram equalized grayscale scan |
| **Image Preprocessing** | ~10 ms | **3 – 5 ms** | Direct NumPy/PIL vector transforms |
| **ResNet-18 Forward Pass**| ~80 ms | **35 – 55 ms (CPU)** | `torch.no_grad()`, `model.eval()`, warm cache |
| **Total Pipeline** | **~520 ms** | **< 100 ms** | **Sub-100ms Target Met!** |

---

## 🧠 LangChain Agentic Layer: Emotion-to-Action

Emotix AI does not just predict expressions—it acts on them:

| Perceived State | Confidence | Agent Reaction | Dispatched Wellness Tool |
| :--- | :--- | :--- | :--- |
| **Fear / Anxiety** | $> 45\%$ | De-escalates nervous system arousal | `5-4-3-2-1 Sensory Grounding` |
| **Anger / Frustration**| $> 45\%$ | Validates boundary without defensiveness | `Box Breathing (4-4-4-4)` |
| **Sadness** | $> 45\%$ | Active compassionate listening | `Emotional Space / Validation` |
| **Joy / Happiness** | $> 50\%$ | Dopamine anchoring and savoring | `Celebration & Savoring Booster` |
| **Surprise** | Any | Exploratory clarification | `Perspective Inquiry` |

---

## 🏋️ Model Training on FER2013

### 1. Download Dataset
Place `fer2013.csv` from Kaggle into `data/fer2013.csv`.

### 2. Run Training Loop
```bash
python training/train.py \
    --csv_path data/fer2013.csv \
    --epochs 25 \
    --batch_size 64 \
    --lr 0.0001 \
    --output_path weights/resnet18_fer2013_best.pth
```

### 3. Evaluate Model & Confusion Matrix
```bash
python training/evaluate.py \
    --weights_path weights/resnet18_fer2013_best.pth \
    --csv_path data/fer2013.csv \
    --cm_output confusion_matrix.png
```

*(Tip: To test the training code instantly without the 300MB dataset, simply pass `--synthetic`!)*

---

## 🚢 AWS EC2 & NGINX Production Deployment

### 1. Launch EC2 Instance
- Instance Type: `t3.medium` (or `g4dn.xlarge` for GPU)
- OS: Ubuntu 22.04 LTS
- Security Group Inbound: `22` (SSH), `80` (HTTP), `443` (HTTPS)

### 2. Run Automated Deployment
```bash
git clone https://github.com/your-username/emotix-ai.git
cd emotix-ai
chmod +x deploy/aws_setup.sh
./deploy/aws_setup.sh
```

---

## 📚 Complete Learning Curriculum

To understand every line of code and rebuild this system yourself, read our deep-dive guides:
1. [01 System Architecture](docs/01_SYSTEM_ARCHITECTURE.md)
2. [02 Model Training & FER2013 Deep Dive](docs/02_MODEL_TRAINING_GUIDE.md)
3. [03 FastAPI Inference Engine & Sub-100ms Optimization](docs/03_FASTAPI_INFERENCE_ENGINE.md)
4. [04 LangChain Agentic Layer & Psychological Attunement](docs/04_LANGCHAIN_AGENTIC_LAYER.md)
5. [05 AWS EC2 & NGINX Production Deployment](docs/05_AWS_EC2_NGINX_DEPLOYMENT.md)
6. [06 Step-by-Step Rebuild Challenge Guide](docs/06_REBUILD_CHALLENGE_GUIDE.md)
