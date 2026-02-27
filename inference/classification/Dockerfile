# Build from repo root: docker build -f inference/classification/Dockerfile .
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY inference/classification/requirements.txt ./inference/classification/
RUN pip install --no-cache-dir -r inference/classification/requirements.txt

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY common /app/common
COPY inference/classification/app /app/inference/classification/app
ENV PYTHONPATH=/app/inference/classification:/app
RUN mkdir -p /home/appuser/.cache/torch && chown -R appuser:appuser /home/appuser/.cache
USER appuser
WORKDIR /app/inference/classification
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
