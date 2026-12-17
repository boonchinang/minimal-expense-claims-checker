# Built from the REPO ROOT, so COPY paths are repo-relative.
# Contract: EXPOSE 8000, serve GET /health, API under /api, page at /.
# Adapted from minimal-crew's cicd/Dockerfile.backend (expense-only: no topic crew).
#
# This image serves the page at / (see backend/static) — there is no separate
# frontend image. CrewAI needs no GPU and pulls no torch/chromadb, so the image
# stays a plain python-slim.
FROM python:3.12-slim
# Install the distro's outstanding security fixes on every build.
RUN apt-get update \
 && apt-get upgrade -y \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# Wheels-only install: the slim image has no compiler, so a dependency without a
# wheel fails fast and legibly instead of dying in a source build.
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt
# The expense crew is imported from src/ (path-inserted by main.py); the API and
# the page live in backend/; the claims and the policy document live in data/,
# which claims_store resolves at /app/data in this layout.
COPY src/ ./src/
COPY data/ ./data/
COPY backend/ .
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
