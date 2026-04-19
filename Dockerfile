# syntax=docker/dockerfile:1
# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    # OpenGL / EGL — MediaPipe loads these even in CPU-only mode
    libgl1 \
    libglx-mesa0 \
    libgles2 \
    libegl1 \
    libegl-mesa0 \
    libgbm1 \
    libglapi-mesa \
    # X11 stubs — MediaPipe dlopen's these on import
    libx11-6 \
    libxext6 \
    libxrender1 \
    # GLib / OpenMP
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app
COPY . .

RUN chmod +x /app/entrypoint.sh && mkdir -p /tmp/body-scan-jobs

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ORT_NO_CUDA=1 \
    MODELS_DIR=/app/models \
    BODY_SCAN_OUTPUT_DIR=/tmp/body-scan-jobs \
    BODY_SCAN_LOG_LEVEL=INFO

# Models are stored in a volume — downloaded on first start, reused after.
VOLUME ["/app/models"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "body_scan.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
