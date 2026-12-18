FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1

# System runtime libs required by faiss-cpu, onnxruntime, and opencv-python-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy backend source code
COPY main.py .
COPY src ./src

# Persistent directories for SQLite DB, uploaded images, and cached ONNX models
RUN mkdir -p /app/data/uploads /app/models

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:5000/api/health || exit 1

CMD ["uvicorn", "find2gether.app:app", "--host", "0.0.0.0", "--port", "5000"]
