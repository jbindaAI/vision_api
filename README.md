# ML Backend Platform

Backend infrastructure for an image-based ML system: classification, detection, and semantic segmentation.

## Architecture

- **ML Orchestrator** – Single entry point (FastAPI), routes to inference services

### Deployment

Deployment uses a single uvicorn worker per pod. Scale horizontally via HPA (more pods), not vertically (more workers). This aligns with Prometheus metrics export via `make_asgi_app` and avoids multiprocess registry complexity.
- **Inference services** – Classification, Detection, Segmentation (one service per task)
- **Kubernetes** – Deployments, Services, HPA per service
- **Observability** – Prometheus, Grafana, OpenTelemetry, structured JSON logs

## Repository layout

```
orchestrator/     # API gateway and router
inference/        # classification, detection, segmentation
common/           # Shared schemas, logging, metrics, tracing
k8s/              # Kubernetes manifests
scripts/          # Build and deploy scripts
```

## Quick start (local)

```bash
# Build and run with Docker Compose
docker-compose up --build
```

## API

- `POST /predict/classification` – Image classification
- `POST /predict/detection` – Object detection
- `POST /predict/segmentation` – Semantic segmentation
- `GET /health` – Health check
- `GET /metrics` – Prometheus metrics (internal only)

Request: `multipart/form-data` with `file` (image) and optional `model_version`.

## License

Internal use.
