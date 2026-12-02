/**
 * Emotix AI - Frontend Controller & Real-Time Stream Engine
 */

const EMOTION_COLORS = {
    "Angry": "#ef4444",
    "Disgust": "#10b981",
    "Fear": "#a855f7",
    "Happy": "#22c55e",
    "Sad": "#38bdf8",
    "Surprise": "#f59e0b",
    "Neutral": "#94a3b8"
};

const state = {
    streaming: false,
    webcamStream: null,
    frameInterval: null,
    latestEmotion: "Neutral",
    latestConfidence: 0.5,
    latestProbabilities: {},
    inFlightRequest: false
};

// DOM Elements
const video = document.getElementById("webcamVideo");
const canvas = document.getElementById("outputCanvas");
const ctx = canvas.getContext("2d");
const placeholder = document.getElementById("webcamPlaceholder");
const startBtn = document.getElementById("startBtn");
const chatMessages = document.getElementById("chatMessages");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const systemStatusDot = document.getElementById("systemStatusDot");
const latencyGauge = document.getElementById("latencyGauge");

// Health check on startup
async function checkHealth() {
    try {
        const res = await fetch("/api/v1/health");
        const data = await res.json();
        if (data.status === "healthy") {
            systemStatusDot.classList.add("active");
            document.getElementById("systemStatusText").innerText = `Ready (${data.device.toUpperCase()})`;
            if (data.sample_inference_ms) {
                latencyGauge.innerText = `${data.sample_inference_ms} ms`;
            }
        }
    } catch (err) {
        console.error("Health check error:", err);
    }
}

// Start / Stop Webcam
async function toggleWebcam() {
    if (state.streaming) {
        stopWebcam();
    } else {
        await startWebcam();
    }
}

async function startWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: "user" }
        });
        video.srcObject = stream;
        await video.play();
        state.webcamStream = stream;
        state.streaming = true;

        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;
        placeholder.style.display = "none";
        startBtn.innerHTML = "<span>⏹ Stop Webcam</span>";
        startBtn.classList.replace("btn-primary", "btn-secondary");

        // Start capture loop
        state.frameInterval = setInterval(captureAndPredict, 110);
    } catch (err) {
        alert("Camera access denied or unavailable: " + err.message);
    }
}

function stopWebcam() {
    if (state.frameInterval) clearInterval(state.frameInterval);
    if (state.webcamStream) {
        state.webcamStream.getTracks().forEach(track => track.stop());
    }
    state.streaming = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    placeholder.style.display = "flex";
    startBtn.innerHTML = "<span>🎥 Start Webcam</span>";
    startBtn.classList.replace("btn-secondary", "btn-primary");
}

// Capture Frame and query FastAPI /api/v1/predict/frame
async function captureAndPredict() {
    if (!state.streaming || state.inFlightRequest) return;

    // Draw video to canvas
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Export compressed JPEG base64 frame
    const base64Image = canvas.toDataURL("image/jpeg", 0.7);

    state.inFlightRequest = true;
    try {
        const res = await fetch("/api/v1/predict/frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ base64_image: base64Image })
        });
        const data = await res.json();

        if (data.success) {
            renderDetections(data.faces);
            updateLatency(data.latency_breakdown_ms);
        }
    } catch (err) {
        console.error("Frame prediction error:", err);
    } finally {
        state.inFlightRequest = false;
    }
}

// Draw bounding boxes on canvas
function renderDetections(faces) {
    if (!faces || faces.length === 0) return;

    const primaryFace = faces[0];
    state.latestEmotion = primaryFace.dominant_emotion;
    state.latestConfidence = primaryFace.confidence;
    state.latestProbabilities = primaryFace.probabilities;

    // Update Banner & Meters
    document.getElementById("detectedEmoji").innerText = primaryFace.emoji;
    document.getElementById("detectedEmotionText").innerText = primaryFace.dominant_emotion;
    document.getElementById("detectedConfidenceText").innerText = `${(primaryFace.confidence * 100).toFixed(0)}%`;

    updateProbabilityBars(primaryFace.probabilities);

    // Draw Box
    faces.forEach(face => {
        const { x, y, w, h } = face.bounding_box;
        const color = EMOTION_COLORS[face.dominant_emotion] || "#3b82f6";

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, 8);
        ctx.stroke();

        // Label Tag
        const tagText = `${face.emoji} ${face.dominant_emotion} ${(face.confidence * 100).toFixed(0)}%`;
        ctx.font = "bold 14px Inter, sans-serif";
        const tagWidth = ctx.measureText(tagText).width + 16;
        const tagHeight = 26;

        ctx.fillStyle = color;
        ctx.fillRect(x, Math.max(0, y - tagHeight), tagWidth, tagHeight);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(tagText, x + 8, Math.max(16, y - 8));
    });
}

function updateProbabilityBars(probs) {
    for (const [emotion, val] of Object.entries(probs)) {
        const fill = document.getElementById(`bar-${emotion.toLowerCase()}`);
        const text = document.getElementById(`val-${emotion.toLowerCase()}`);
        if (fill && text) {
            const percent = (val * 100).toFixed(1);
            fill.style.width = `${percent}%`;
            fill.style.backgroundColor = EMOTION_COLORS[emotion] || "#3b82f6";
            text.innerText = `${percent}%`;
        }
    }
}

function updateLatency(breakdown) {
    if (!breakdown) return;
    document.getElementById("latTotal").innerText = `${breakdown.total}ms`;
    document.getElementById("latDet").innerText = `${breakdown.detection || 0}ms`;
    document.getElementById("latPre").innerText = `${breakdown.preprocessing || 0}ms`;
    document.getElementById("latInf").innerText = `${breakdown.inference || 0}ms`;
    latencyGauge.innerText = `${breakdown.total} ms`;
}

// Chat with LangChain Agent
async function sendChatMessage(overrideText = null) {
    const text = overrideText || chatInput.value.trim();
    if (!text) return;

    if (!overrideText) chatInput.value = "";

    // Append User Message
    appendMessage("user", text);

    // Prepare payload with real-time emotion attunement
    const payload = {
        message: text,
        dominant_emotion: state.latestEmotion,
        confidence: state.latestConfidence,
        probabilities: state.latestProbabilities
    };

    // Add typing indicator
    const typingId = appendTypingIndicator();

    try {
        const res = await fetch("/api/v1/agent/respond", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        removeTypingIndicator(typingId);

        if (data.success) {
            appendMessage("assistant", data.reply, data.tool_triggered);
        }
    } catch (err) {
        removeTypingIndicator(typingId);
        appendMessage("assistant", "I am having trouble connecting to my reasoning engine right now: " + err.message);
    }
}

function appendMessage(role, content, toolName = null) {
    const div = document.createElement("div");
    div.className = `message ${role}`;

    // Format markdown bolding
    let formatted = content.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    formatted = formatted.replace(/\n/g, '<br/>');

    div.innerHTML = formatted;

    if (toolName) {
        const toolBadge = document.createElement("div");
        toolBadge.className = "tool-pill";
        toolBadge.innerHTML = `⚙️ Triggered Tool: <strong>${toolName}</strong>`;
        div.appendChild(toolBadge);
    }

    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendTypingIndicator() {
    const id = "typing-" + Date.now();
    const div = document.createElement("div");
    div.id = id;
    div.className = "message assistant";
    div.innerHTML = "<em>Emotix is thinking & observing...</em>";
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
}

function removeTypingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

async function resetMemory() {
    await fetch("/api/v1/agent/reset", { method: "POST" });
    chatMessages.innerHTML = "";
    appendMessage("assistant", "Conversation state reset. How are you feeling right now?");
}

// Event Listeners
startBtn.addEventListener("click", toggleWebcam);
sendBtn.addEventListener("click", () => sendChatMessage());
chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") sendChatMessage();
});

// Prompt Pills
document.querySelectorAll(".pill").forEach(pill => {
    pill.addEventListener("click", () => {
        sendChatMessage(pill.innerText);
    });
});

// Run Health Check
checkHealth();
