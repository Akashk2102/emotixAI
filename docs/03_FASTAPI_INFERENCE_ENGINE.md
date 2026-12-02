# Emotix AI – FastAPI Inference Engine & Sub-100ms Architecture

## 1. The Lifespan Context Manager Pattern

In modern FastAPI (v0.93+), startup and shutdown events are managed using Python's `@asynccontextmanager`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ==========================================
    # 1. APPLICATION STARTUP (Pre-caching Phase)
    # ==========================================
    # Load model weights from disk to RAM / VRAM once:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_emotion_model(weights_path="weights/resnet18_fer2013_best.pth", device=device)
    detector = FaceDetector()
    pipeline = EmotionInferencePipeline(model, detector, device=device)
    
    # Store on app.state for non-blocking concurrent request handling:
    app.state.pipeline = pipeline
    
    # Warmup forward pass:
    dummy = torch.zeros((1, 3, 224, 224), device=device)
    with torch.no_grad():
        _ = model(dummy)
        
    yield  # Application serves incoming requests with zero disk reload latency!
    
    # ==========================================
    # 2. APPLICATION SHUTDOWN (Cleanup Phase)
    # ==========================================
    del app.state.pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

---

## 2. Face Region-of-Interest (ROI) Extraction

A webcam frame typically has dimensions like $640 \times 480$. Passing this entire frame to ResNet-18 will fail because the face might only occupy $15\%$ of the pixels, with the rest being background clutter.

### Pipeline Steps:
1. **Grayscale Conversion & Histogram Equalization**:
   Enhances contrast across uneven indoor lighting:
   ```python
   gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
   gray = cv2.equalizeHist(gray)
   ```
2. **Haar Cascade Face Detection**:
   ```python
   faces = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
   ```
3. **Margin Padding Expansion**:
   Standard bounding boxes often crop tightly at the eyebrows or chin. We apply a $15\%$ margin expansion so critical emotion markers (eyebrows arching, jaw dropping) are preserved:
   ```python
   dw = int(w * 0.15)
   dh = int(h * 0.15)
   x1, y1 = max(0, x - dw), max(0, y - dh)
   x2, y2 = min(img_w, x + w + dw), min(img_h, y + h + dh)
   face_roi = image[y1:y2, x1:x2]
   ```

---

## 3. Real-Time Streaming over REST (Base64 vs WebSockets)

For real-time webcam processing:
1. The client captures video frames to a hidden HTML5 `<canvas>` element at 100ms intervals.
2. The canvas encodes the image to a lightweight JPEG Base64 string:
   ```javascript
   const base64Image = canvas.toDataURL("image/jpeg", 0.7);
   ```
3. The client issues a non-blocking `fetch('/api/v1/predict/frame', { method: 'POST', body: ... })`.
4. If an in-flight request is already pending, subsequent frames are skipped to avoid client-side queue congestion.
