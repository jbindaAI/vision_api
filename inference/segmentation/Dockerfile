# Build from repo root: docker build -f inference/segmentation/Dockerfile .
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY inference/segmentation/requirements.txt ./inference/segmentation/
RUN pip install --no-cache-dir -r inference/segmentation/requirements.txt

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY common /app/common
COPY inference/segmentation/app /app/inference/segmentation/app
ENV PYTHONPATH=/app/inference/segmentation:/app
RUN mkdir -p /home/appuser/.ultralytics && chown -R appuser:appuser /home/appuser
USER appuser
WORKDIR /app/inference/segmentation
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
