# ==============================================================================
# Emotix AI - Production Multi-Stage Dockerfile
# Optimized for AWS EC2 Deployment (t3.medium / t3.large or GPU instances)
# ==============================================================================

FROM python:3.10-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies required for OpenCV and image decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU wheel specifically for lightweight cloud hosting
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code and assets
COPY config/ ./config/
COPY src/ ./src/
COPY static/ ./static/
COPY weights/ ./weights/
COPY .env.example .env

# Create non-root user for production security hardening
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose internal FastAPI port
EXPOSE 8000

# Healthcheck to ensure Lifespan model is resident in memory
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Launch with Uvicorn (Single worker prevents redundant GPU/RAM model duplication)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
