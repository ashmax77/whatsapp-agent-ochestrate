# Production Dockerfile for Pizza Hut Brain (Python FastAPI + Multi-Agent Engine)
FROM python:3.12-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/opt/whisper-cache

WORKDIR /app

# Install system dependencies including ffmpeg for audio voice-note processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Bake the default local speech model into the image so a fresh container
# does not download it on the first voice note. Runtime STT_MODEL must match
# this build arg unless the host can download another model.
ARG STT_MODEL=small
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${STT_MODEL}', device='cpu', compute_type='int8')"

# Copy application source code
# Note: brain/.dockerignore explicitly excludes data/knowledge/internal/ per Decision D17
COPY app/ ./app/
COPY data/ ./data/

# Expose default brain port
EXPOSE 8000

# Liveness only. Readiness is GET /health/ready and includes LLM config and Redis when required.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI application with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
