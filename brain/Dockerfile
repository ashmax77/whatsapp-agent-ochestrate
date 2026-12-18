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

# Lean deps (see requirements.docker.txt). Retry until PyPI cooperates.
COPY requirements.docker.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eux; \
    pip_upgraded=0; \
    for i in 1 2 3 4 5 6; do \
      if pip install --default-timeout 300 --upgrade 'pip>=25.1'; then \
        pip_upgraded=1; \
        break; \
      fi; \
      sleep 15; \
    done; \
    if [ "$pip_upgraded" != 1 ]; then \
      echo "pip upgrade failed after 6 attempts"; \
      exit 1; \
    fi; \
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
      echo "pip install attempt $i"; \
      pip install --resume-retries 50 --default-timeout 300 -r requirements.docker.txt && exit 0; \
      echo "attempt $i failed; sleeping"; \
      sleep 20; \
    done; \
    echo "All pip install attempts failed"; \
    exit 1

# Speech model bake is opt-in; lean images skip faster-whisper unless requirements.docker.txt includes it.
ARG STT_MODEL=small
ARG BAKE_STT=0
RUN if [ "$BAKE_STT" = "1" ]; then \
      python -c "from faster_whisper import WhisperModel; WhisperModel('${STT_MODEL}', device='cpu', compute_type='int8')"; \
    else \
      echo "Skipping Whisper bake (BAKE_STT=$BAKE_STT)"; \
    fi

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
