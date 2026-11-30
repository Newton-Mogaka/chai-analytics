# syntax = docker/dockerfile:1.4

# =============================================================================
# SHARED BASE IMAGE — Build ONCE, reuse for both ML and API services
# Contains all common Python dependencies to eliminate duplication
# =============================================================================
FROM python:3.12-slim AS base

WORKDIR /app

# System dependencies — single layer, cached aggressively
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip --no-cache-dir

# =============================================================================
# SHARED PYTHON DEPENDENCIES (pinned versions for reproducibility)
# =============================================================================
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
# ML service imports Flask for potential future HTTP endpoints / health checks
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-cache-dir \
    flask==3.1.0 \
    flask-jwt-extended==4.7.1 \
    flask-cors==4.0.0 \
    gunicorn==23.0.0 \
    werkzeug==3.0.6

# Create non-root user (shared)
RUN adduser --disabled-password --gecos "" appuser

# Default to non-root
USER appuser