# Emotix AI – System Architecture Deep-Dive

## 1. System Overview

**Emotix AI** is an end-to-end, real-time facial expression analysis and empathetic conversational assistant. It combines:
1. **Computer Vision**: ResNet-18 Deep Convolutional Neural Network fine-tuned on FER2013.
2. **Inference Optimization**: FastAPI with Lifespan in-memory caching achieving sub-100ms latency.
3. **Agentic Layer**: LangChain-powered orchestration connecting perceived emotions with supportive LLM responses and psychological wellness tools.
4. **Cloud Infrastructure**: Dockerized container stack deployed on AWS EC2 behind an NGINX reverse proxy.

```
                           +--------------------------+
                           |  Client (Webcam / Image) |
                           +-------------+------------+
                                         |
                                         | HTTP POST (/api/v1/predict/frame)
                                         v
+---------------------------------------------------------------------------------+
|                             AWS EC2 / NGINX Proxy                               |
|   - Rate Limiting (30 req/s)                                                    |
|   - SSL / HTTPS Termination                                                     |
|   - Gzip Compression                                                            |
+----------------------------------------+----------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
|                              FastAPI REST Engine                                |
|                                                                                 |
|  [Lifespan Cache: ResNet-18 & Haar Cascade resident in RAM/VRAM]                |
|                                                                                 |
|    +--------------------+       +--------------------+      +----------------+  |
|    |  OpenCV Detector   | ----> | Preprocessor       | ---> | ResNet-18 CNN  |  |
|    |  (Face ROI Crops)  |       | (Resize / Norm)    |      | (7 Logits)     |  |
|    +--------------------+       +--------------------+      +-------+--------+  |
|                                                                     |           |
|                                                                     v           |
|                                                             Softmax Distribution|
|                                                             (Angry..Neutral)    |
+----------------------------------------+----------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
|                         LangChain Agentic Layer                                 |
|                                                                                 |
|   1. Emotion Attunement: Ingests dominant emotion + confidence                  |
|   2. Multi-Step Tool Dispatch:                                                  |
|      - Fear/Anxiety -> 5-4-3-2-1 Sensory Grounding Tool                         |
|      - Anger -> Box Breathing Tool (4-4-4-4)                                    |
|      - Happy -> Joy Celebration Savoring Tool                                   |
|   3. Stateful Memory: ConversationBufferMemory tracking interaction history     |
|   4. Empathetic LLM Generation (OpenAI Chat / Local Offline Empathetic Engine)  |
+---------------------------------------------------------------------------------+
```

---

## 2. Latency Optimization: From ~500ms to <100ms

In standard machine learning tutorials, a script often executes:
```python
# ANTI-PATTERN (500ms+ per request)
@app.post("/predict")
def predict(file: UploadFile):
    model = torch.load("model.pth")  # DISK I/O OVERHEAD: ~350-450ms
    tensor = preprocess(file)
    output = model(tensor)           # COLD RUNTIME ALLOCATION: ~100ms
    return output
```

### How Emotix AI Achieves Sub-100ms:
1. **FastAPI Lifespan Context Manager**:
   - Model weights are loaded **once** into memory when the server boots up (`app.state.pipeline`).
   - Zero disk reads during API requests.
2. **Startup Warmup Pass**:
   - During startup, a dummy tensor `torch.zeros((1, 3, 224, 224))` is passed through the model.
   - This primes PyTorch memory allocators and caches CUDA/CPU computation kernels.
3. **Inference Mode & Autograd Disabling**:
   - Using `torch.no_grad()` prevents PyTorch from building a dynamic computation graph.
   - `model.eval()` freezes BatchNorm and Dropout layers, cutting computation overhead in half.
4. **Vectorized Batch Processing**:
   - If multiple faces are detected in a frame, they are concatenated into a single 4D batch tensor `(B, 3, 224, 224)` and evaluated in a single forward pass instead of sequentially looping.

### Latency Budget Breakdown:
| Pipeline Phase | Typical CPU Latency | Typical GPU Latency | Notes |
| :--- | :--- | :--- | :--- |
| **Face Detection (Haar)** | 10 – 18 ms | 10 – 18 ms | Fast CPU cascade scan |
| **Image Preprocessing** | 3 – 6 ms | 2 – 4 ms | OpenCV BGR to RGB, PIL Resize, Normalize |
| **ResNet-18 Forward Pass** | 35 – 55 ms | 6 – 12 ms | Optimized convolutional inference |
| **Softmax & Postprocess** | < 1 ms | < 1 ms | Argmax and probability distribution |
| **Total Pipeline** | **~50 – 80 ms** | **~20 – 35 ms** | **Well below 100ms budget!** |
