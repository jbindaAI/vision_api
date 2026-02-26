# ML Backend Platform

Backend infrastructure for an image-based ML system: classification, detection, and semantic segmentation.

## Architecture

- **ML Orchestrator** – Single entry point (FastAPI), routes to inference services

### Deployment

Deployment uses a single uvicorn worker per service. Docker Compose only.
- **Inference services** – Classification, Detection, Segmentation (one service per task)
- **Observability** – Prometheus, Grafana, OpenTelemetry, structured JSON logs

## Repository layout

```
orchestrator/     # API gateway and router
inference/        # classification, detection, segmentation
common/           # Shared schemas, logging, metrics, tracing
prometheus/       # Prometheus config
grafana/          # Grafana provisioning (datasources, dashboards)
scripts/          # Build and run scripts
```

## Quick start (local)

```bash
# Build and run with Docker Compose
docker compose up --build
```

Services: Orchestrator (8000), Classification (8001), Detection (8002), Segmentation (8003), Prometheus (9090), Grafana (3000, admin/admin).

## API

- `POST /predict/classification` – Image classification
- `POST /predict/detection` – Object detection
- `POST /predict/segmentation` – Semantic segmentation
- `GET /health` – Health check
- `GET /metrics` – Prometheus metrics (internal only)

Request: `multipart/form-data` with `file` (image) and optional `model_version`.

## License

Internal use.
