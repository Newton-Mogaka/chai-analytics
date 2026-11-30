# syntax = docker/dockerfile:1.4

# =============================================================================
# MULTI-STAGE BUILD: Shared base + ML Engine + API Service
# Build commands:
#   docker build --target ml-engine -f Dockerfile.ml -t chaimterics-ml .
#   docker build --target api -f Dockerfile.ml -t chaimterics-api ./api
# =============================================================================

# -----------------------------------------------------------------------------
# STAGE 1: SHARED BASE — Common dependencies for both services
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS shared-base

WORKDIR /app

# System dependencies — single layer
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip --no-cache-dir

# -----------------------------------------------------------------------------
# SHARED PYTHON DEPENDENCIES (pinned versions)
# -----------------------------------------------------------------------------
# Data & compute
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.2.3 \
    scipy==1.11.4 \
    pyarrow==17.0.0

# Serialization & storage
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    joblib==1.4.2 \
    pymongo==4.9.2

# HTTP & config
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    requests==2.32.3 \
    python-dotenv

# API runtime (Flask stack) — needed by BOTH services
# Flask 3.1.0 requires Werkzeug>=3.1; let pip resolve compatible version
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    flask==3.1.0 \
    flask-jwt-extended==4.7.1 \
    flask-cors==4.0.0 \
    gunicorn==23.0.0

# Non-root user
RUN adduser --disabled-password --gecos "" appuser
USER appuser


# -----------------------------------------------------------------------------
# STAGE 2: ML ENGINE — Training service with PyTorch + PyG (minimal)
# -----------------------------------------------------------------------------
FROM shared-base AS ml-engine

USER root
WORKDIR /app

# -----------------------------------------------------------------------------
# PyTorch CORE ONLY (CPU) — no torchvision, no torchaudio
# -----------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    torch==2.4.1 \
    --index-url https://download.pytorch.org/whl/cpu

# -----------------------------------------------------------------------------
# PyG MINIMAL — only what SAGEConv actually needs
#   Required: pyg-lib, torch-scatter, torch-sparse
#   NOT needed: torch-cluster, torch-spline-conv
# -----------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    pyg-lib \
    torch-scatter \
    torch-sparse \
    -f https://data.pyg.org/whl/torch-2.4.1+cpu.html

# Python API only (SAGEConv, Data) — skip optional deps via --no-deps
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir --no-deps torch-geometric

# -----------------------------------------------------------------------------
# ML TRAINING LIBRARIES
# -----------------------------------------------------------------------------
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    xgboost==2.1.1 \
    scikit-learn==1.5.2 \
    lightgbm \
    statsmodels \
    pmdarima

# AI Agent
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir groq

# ONNX export (run once after training to create xgb_yield.onnx)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir skl2onnx onnx

# -----------------------------------------------------------------------------
# APPLICATION CODE (copied last for cache efficiency)
# -----------------------------------------------------------------------------
# data/ is mounted as a volume at runtime (excluded from build context via .dockerignore)
COPY --chown=appuser:appuser scripts/ /app/scripts/
COPY --chown=appuser:appuser models/ /app/models/

USER appuser

# Verification
RUN python -c "import torch; import torch_geometric; import xgboost; import sklearn; print('ML deps OK')"

# Keep alive for interactive development
CMD ["tail", "-f", "/dev/null"]


# -----------------------------------------------------------------------------
# STAGE 3: API SERVICE — Inference only (onnxruntime, no training libs)
# -----------------------------------------------------------------------------
FROM shared-base AS api

USER root
WORKDIR /app

# ONNX Runtime for XGBoost inference (replaces full xgboost ~150MB)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir onnxruntime==1.18.0

# Application code
COPY --chown=appuser:appuser api/ /app/
COPY --chown=appuser:appuser models/ /app/models/

USER appuser

EXPOSE 5000

ENV FLASK_ENV=production
ENV FLASK_DEBUG=0
ENV FLASK_APP=app.py

CMD ["gunicorn", "--bind", "0.0.0.0:10000", "--workers", "2", "app:app"]