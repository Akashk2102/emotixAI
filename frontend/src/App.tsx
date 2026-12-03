import { ChangeEvent, useEffect, useRef, useState } from "react";
import { DetectedFaceExpression, HealthResponse, PredictionResponse } from "./types";

const EXPRESSIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"] as const;

const EXPRESSION_COLORS: Record<string, string> = {
  Angry: "#ef4444",
  Disgust: "#10b981",
  Fear: "#a855f7",
  Happy: "#22c55e",
  Sad: "#38bdf8",
  Surprise: "#f59e0b",
  Neutral: "#94a3b8",
};

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef<boolean>(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [fps, setFps] = useState<number>(0);

  useEffect(() => {
    fetch("/health")
      .then((res) => res.json())
      .then((data: HealthResponse) => setHealth(data))
      .catch(() => setError("Unable to reach backend /health endpoint."));

    return () => stopWebcam();
  }, []);

  const drawFacesOnCanvas = (faces: DetectedFaceExpression[]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    faces.forEach((face) => {
      const { x, y, w, h } = face.bounding_box;
      const color = EXPRESSION_COLORS[face.predicted_expression] ?? "#3b82f6";

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      const label = `${face.predicted_expression} (${(face.confidence * 100).toFixed(1)}%)`;
      ctx.font = "bold 14px Inter, sans-serif";
      const textWidth = ctx.measureText(label).width + 12;
      const boxY = Math.max(0, y - 24);

      ctx.fillStyle = color;
      ctx.fillRect(x, boxY, textWidth, 24);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, x + 6, boxY + 17);
    });
  };

  const handleImageUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    stopWebcam();
    setError(null);
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload?.detail || `API returned status ${res.status}`);
      }

      const data = payload as PredictionResponse;
      setPrediction(data);

      const img = new Image();
      img.onload = () => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
        drawFacesOnCanvas(data.faces);
      };
      img.src = URL.createObjectURL(file);
    } catch (err) {
      setPrediction(null);
      setError(err instanceof Error ? err.message : "Failed to classify uploaded image.");
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const captureFrame = async () => {
    if (inFlightRef.current) return;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const base64Image = canvas.toDataURL("image/jpeg", 0.75);
    inFlightRef.current = true;
    const t0 = performance.now();

    try {
      const res = await fetch("/api/v1/predict/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base64_image: base64Image }),
      });

      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload?.detail || `Webcam frame request failed (${res.status})`);
      }

      const data = payload as PredictionResponse;
      setPrediction(data);
      setError(data.faces_detected === 0 ? "No face detected in current webcam frame." : null);
      drawFacesOnCanvas(data.faces);

      const roundTripMs = performance.now() - t0;
      if (roundTripMs > 0) setFps(Number((1000 / roundTripMs).toFixed(1)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Webcam prediction failed.");
    } finally {
      inFlightRef.current = false;
    }
  };

  const startWebcam = async () => {
    setError(null);
    setLoading(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setStreaming(true);
      timerRef.current = window.setInterval(captureFrame, 120);
    } catch (err) {
      setError(err instanceof Error ? `Camera error: ${err.message}` : "Camera access denied.");
    } finally {
      setLoading(false);
    }
  };

  const stopWebcam = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setStreaming(false);
    setFps(0);
  };

  const primaryFace = prediction?.faces?.[0] ?? null;
  const probabilities = primaryFace?.probabilities ?? {};

  return (
    <div className="page">
      <header className="header">
        <div>
          <div className="title">Emotix AI – Real-Time Facial Expression Classification</div>
          <div className="subtitle">
            PyTorch ResNet-18 + OpenCV/MediaPipe Face Detection + FastAPI
          </div>
        </div>
        <div className="health-pill">
          <span className={`dot ${health?.status === "healthy" ? "healthy" : ""}`} />
          <span>
            {health
              ? `${health.status.toUpperCase()} (${health.model_type} / ${health.runtime})`
              : "Checking backend..."}
          </span>
        </div>
      </header>

      <div className="disclaimer">
        <strong>Scope Note:</strong> This system classifies <strong>visible facial expressions</strong>{" "}
        into seven categories (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral). It does not
        claim to identify internal emotional states.
      </div>

      <div className="grid">
        <section className="card">
          <div className="card-title">
            <span>Camera / Image Input</span>
            <span>{prediction ? `${prediction.faces_detected} face(s)` : "Idle"}</span>
          </div>

          <div className="controls">
            <button
              className="btn btn-primary"
              onClick={streaming ? stopWebcam : startWebcam}
              disabled={loading}
            >
              {streaming ? "Stop Webcam" : "Start Webcam"}
            </button>

            <button
              className="btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading}
            >
              Upload Image
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              style={{ display: "none" }}
              onChange={handleImageUpload}
            />
          </div>

          <div className="canvas-box">
            <video ref={videoRef} playsInline muted style={{ display: "none" }} />
            <canvas ref={canvasRef} />
            {!streaming && !prediction && !loading && (
              <div className="placeholder">
                Start your webcam or upload a face image to classify visible facial expressions.
              </div>
            )}
          </div>

          {loading && <div className="loading-banner">Analyzing image...</div>}
          {error && <div className="error-banner">{error}</div>}
        </section>

        <section className="card">
          <div className="card-title">
            <span>Prediction & Class Probabilities</span>
          </div>

          <div className="summary-box">
            <div>
              <div className="subtitle">Predicted Expression</div>
              <div className="expression-main">
                {primaryFace
                  ? `${primaryFace.emoji} ${primaryFace.predicted_expression}`
                  : "No active prediction"}
              </div>
            </div>
            <div className="confidence-badge">
              {primaryFace ? `${(primaryFace.confidence * 100).toFixed(1)}%` : "--%"}
            </div>
          </div>

          <div className="prob-list">
            {EXPRESSIONS.map((label) => {
              const prob = probabilities[label] ?? 0;
              const pct = (prob * 100).toFixed(1);
              return (
                <div className="prob-row" key={label}>
                  <span>{label}</span>
                  <div className="track">
                    <div
                      className="fill"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: EXPRESSION_COLORS[label],
                      }}
                    />
                  </div>
                  <span style={{ textAlign: "right", fontFamily: "monospace" }}>{pct}%</span>
                </div>
              );
            })}
          </div>

          <div className="metrics-row">
            <div className="metric-tile">
              <div className="metric-label">Pipeline Latency</div>
              <div className="metric-val">
                {prediction ? `${prediction.latency_breakdown_ms.total} ms` : "--"}
              </div>
            </div>
            <div className="metric-tile">
              <div className="metric-label">Model Pass</div>
              <div className="metric-val">
                {prediction?.latency_breakdown_ms.inference != null
                  ? `${prediction.latency_breakdown_ms.inference} ms`
                  : "--"}
              </div>
            </div>
            <div className="metric-tile">
              <div className="metric-label">Webcam FPS</div>
              <div className="metric-val">{streaming ? `${fps} FPS` : "--"}</div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
