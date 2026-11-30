# syntax = docker/dockerfile:1.4

# =============================================================================
# ML ENGINE — Extends shared base, adds ML-specific dependencies
# Build context: . (repo root)
# =============================================================================
FROM docker/base.Dockerfile AS base

# Switch back to root for ML-specific installs
USER root

WORKDIR /app

# =============================================================================
# ML TRAINING DEPENDENCIES (heavy — only in ML service)
# =============================================================================
# PyTorch + PyTorch Geometric (CPU wheels)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    torch==2.4.1 \
    torchvision==0.19.1 \
    torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cpu

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    pyg-lib \
    torch-scatter \
    torch-sparse \
    torch-cluster \
    torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.4.1+cpu.html

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir torch-geometric

# ML training libraries (xgboost, lightgbm, statsmodels, pmdarima)
# These are ONLY needed for training — not for inference
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    xgboost==2.1.1 \
    scikit-learn==1.5.2 \
    lightgbm \
    statsmodels \
    pmdarima

# AI Agent dependencies
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir groq

# =============================================================================
# APPLICATION CODE (copied last for cache efficiency)
# =============================================================================
COPY --chown=appuser:appuser scripts/ /app/scripts/
COPY --chown=appuser:appuser models/ /app/models/
COPY --chown=appuser:appuser data/ /app/data/

# Switch back to non-root user
USER appuser

# =============================================================================
# VERIFICATION
# =============================================================================
RUN python -c "import torch; import torch_geometric; import xgboost; import sklearn; print('ML deps OK')"

# Keep alive for interactive development
CMD ["tail", "-f", "/dev/null"]