# syntax = docker/dockerfile:1.4

# =============================================================================
# API SERVICE — Extends shared base, minimal additions for inference
# Build context: ./api
# =============================================================================
FROM docker/base.Dockerfile AS base

# Switch to root for API-specific installs
USER root

WORKDIR /app

# =============================================================================
# API-SPECIFIC DEPENDENCIES (inference only — no training libraries)
# =============================================================================
# ONNX Runtime for XGBoost model inference (replaces full xgboost ~150MB)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir onnxruntime==1.18.0

# =============================================================================
# APPLICATION CODE
# =============================================================================
COPY --chown=appuser:appuser . /app/
COPY --chown=appuser:appuser ../models /app/models

# Switch back to non-root
USER appuser

EXPOSE 5000

ENV FLASK_ENV=production
ENV FLASK_DEBUG=0
ENV FLASK_APP=app.py

CMD ["gunicorn", "--bind", "0.0.0.0:10000", "--workers", "2", "app:app"]