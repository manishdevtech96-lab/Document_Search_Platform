# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libxcb1 \
        libx11-xcb1 \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Docling depends on torch, and the default wheel drags in the whole CUDA stack
# (~4 GB of nvidia-* packages) even on a CPU-only host. Install the CPU build
# first so the resolver is already satisfied when requirements.txt is processed.
RUN pip install --default-timeout=1000 --retries 10 \
        --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision \
 && pip install --default-timeout=1000 --retries 10 -r requirements.txt

COPY app ./app
COPY mcp_adapter ./mcp_adapter
COPY prompts ./prompts
COPY evaluation ./evaluation

# Run as an unprivileged user. The upload endpoint writes into data/, and a
# container running as root turns any file-write bug into a host-level problem.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data/raw \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
