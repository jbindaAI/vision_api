# Build stage
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install --no-cache-dir --upgrade pip
COPY orchestrator/requirements.txt ./orchestrator/
RUN pip install --no-cache-dir -r orchestrator/requirements.txt

# Runtime stage
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY common /app/common
COPY orchestrator/app /app/orchestrator/app
COPY orchestrator/requirements.txt /app/orchestrator/
ENV PYTHONPATH=/app/orchestrator:/app/common

USER appuser
WORKDIR /app/orchestrator
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
