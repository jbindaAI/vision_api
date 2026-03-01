# ML Vision API

<p align="center">
  <img src="https://raw.githubusercontent.com/jbindaAI/vision_api/main/assets/logo_transparent.png" alt="vit_zoo logo" width="220" />
</p>

A scaffold project of microservices paltform for image-based machine learning inference, enabling easier setup for production ready ML deployment. The platform consists of API Gateway, Orchestrator, Inference Services and prometheus + grafana observability layer.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Microservices Reference](#microservices-reference)
  - [Traefik (API Gateway)](#traefik-api-gateway)
  - [ML Orchestrator](#ml-orchestrator)
  - [Classification Service](#classification-service)
  - [Detection Service](#detection-service)
  - [Segmentation Service](#segmentation-service)
  - [Prometheus](#prometheus)
  - [Grafana](#grafana)
- [API Reference](#api-reference)
- [Monitoring](#monitoring)
- [Local Setup](#local-setup)
- [Configuration](#configuration)
- [Testing](#testing)
- [Project Structure](#project-structure)

## Architecture Overview

The platform implements a two-layer API gateway pattern with dedicated ML inference services and a comprehensive monitoring stack.

```mermaid
flowchart TD
    subgraph external [External Traffic]
        Client[Client]
    end
    
    subgraph gateway [API Gateway Layer]
        Traefik["Traefik :80/:8080"]
    end
    
    subgraph orchestration [Orchestration Layer]
        Orchestrator["ML Orchestrator :8000"]
    end
    
    subgraph inference [Inference Services]
        Classification["Classification Service"]
        Detection["Detection Service"]
        Segmentation["Segmentation Service"]
    end
    
    subgraph monitoring [Monitoring Stack]
        Prometheus["Prometheus :9090"]
        Grafana["Grafana :3000"]
    end
    
    Client -->|":80"| Traefik
    Traefik -->|"/predict/*"| Orchestrator
    Orchestrator --> Classification
    Orchestrator --> Detection
    Orchestrator --> Segmentation
    Classification -.->|"/metrics"| Prometheus
    Detection -.->|"/metrics"| Prometheus
    Segmentation -.->|"/metrics"| Prometheus
    Orchestrator -.->|"/metrics"| Prometheus
    Prometheus --> Grafana
```



### Service Summary


| Service            | Purpose                               | Port            | Technology               |
| ------------------ | ------------------------------------- | --------------- | ------------------------ |
| **Traefik**        | External API gateway / reverse proxy  | 80, 8080        | Traefik                  |
| **Orchestrator**   | Internal API gateway, request routing | 8000 (internal) | FastAPI                  |
| **Classification** | Image classification                  | 8000 (internal) | FastAPI/PyTorch ResNet50 |
| **Detection**      | Object detection                      | 8000 (internal) | FastAPI/YOLO v26n        |
| **Segmentation**   | Instance segmentation                 | 8000 (internal) | FastAPI/YOLO v26n-seg    |
| **Prometheus**     | Metrics collection                    | 9090            | Prometheus               |
| **Grafana**        | Metrics visualization                 | 3000            | Grafana                  |


### Startup Dependency Chain

Services start in the following order based on health check dependencies:

```
Classification Service ─┐
Detection Service ──────┼──► Orchestrator ──► Traefik
Segmentation Service ───┘
                            ↓
                        Prometheus ──► Grafana
```

All inference services must be healthy before the orchestrator starts, and the orchestrator must be healthy before Traefik accepts traffic.

## Microservices Reference

### Traefik (API Gateway)

Traefik serves as the external-facing reverse proxy and load balancer.

**Configuration:** `traefik/traefik.yml`


| Feature           | Description                          |
| ----------------- | ------------------------------------ |
| Entry Point       | Port 80 (HTTP)                       |
| Dashboard         | Port 8080 (for development)          |
| Service Discovery | Docker provider via socket           |
| Routing           | Path-based routing via Docker labels |


**Routing Rules:**

All requests matching `/predict/`* are forwarded to the orchestrator service:

```yaml
labels:
  - "traefik.http.routers.orchestrator.rule=PathPrefix(`/predict`)"
  - "traefik.http.routers.orchestrator.entrypoints=web"
  - "traefik.http.services.orchestrator.loadbalancer.server.port=8000"
```

**Access:**

- API: `http://localhost/predict/`*
- Dashboard: `http://localhost:8080`

### ML Orchestrator

The orchestrator is an internal service built with FastAPI that validates requests and routes them to the appropriate inference service.

**Source:** `orchestrator/`

**Responsibilities:**

- Request validation (content type, file size)
- Routing to inference services
- Request ID propagation
- Error handling and standardized responses
- Prometheus metrics exposure

**Middleware:**

1. **Request ID Middleware**: Extracts or generates a UUID for request tracing, propagates via `X-Request-ID` header
2. **Global Exception Handler**: Returns standardized JSON error responses

**Validation Rules:**

- Allowed content types: `image/jpeg`, `image/png`, `image/webp`
- Maximum upload size: 10 MB (configurable)
- Request timeout: 15 seconds (configurable)

**Internal Endpoints:**


| Endpoint                       | Target Service                               |
| ------------------------------ | -------------------------------------------- |
| `POST /predict/classification` | `http://classification-service:8000/predict` |
| `POST /predict/detection`      | `http://detection-service:8000/predict`      |
| `POST /predict/segmentation`   | `http://segmentation-service:8000/predict`   |


### Classification Service

Image classification using PyTorch with a pre-trained ResNet50 model.

**Source:** `inference/classification/`

**Model:** ResNet50 with ImageNet weights (`ResNet50_Weights.IMAGENET1K_V1`)

**Input:** Image file (JPEG, PNG, WebP)

**Output:**

```json
{
  "label": "golden_retriever",
  "confidence": 0.9234
}
```

**Endpoints:**

- `POST /predict` - Run classification inference
- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics

### Detection Service

Object detection using Ultralytics YOLO.

**Source:** `inference/detection/`

**Model:** YOLO v26n (`yolo26n.pt`)

**Configuration:**

- Confidence threshold: 0.25

**Input:** Image file (JPEG, PNG, WebP)

**Output:**

```json
{
  "boxes": [
    {
      "x1": 100.5,
      "y1": 50.2,
      "x2": 300.8,
      "y2": 250.1,
      "label": "person",
      "confidence": 0.87
    }
  ]
}
```

**Endpoints:**

- `POST /predict` - Run detection inference
- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics

### Segmentation Service

Instance segmentation using Ultralytics YOLO.

**Source:** `inference/segmentation/`

**Model:** YOLO v26n-seg (`yolo26n-seg.pt`)

**Input:** Image file (JPEG, PNG, WebP)

**Output:**

```json
{
  "mask": "<base64-encoded PNG>",
  "segments_info": [
    {
      "id": 1,
      "label_id": 0,
      "label_name": "person",
      "score": 0.94,
      "bbox": [
        85.53334045410156,
        37.22752380371094,
        640.0,
        422.9630432128906
        ]
    }
  ]
}
```

**Endpoints:**

- `POST /predict` - Run segmentation inference
- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics

### Prometheus

Metrics collection server that scrapes all application services.

**Configuration:** `prometheus/prometheus.yml`

**Scrape Configuration:**

- Scrape interval: 15 seconds
- Metrics path: `/metrics`

**Scrape Targets:**


| Job Name               | Target                      |
| ---------------------- | --------------------------- |
| prometheus             | localhost:9090              |
| orchestrator           | orchestrator:8000           |
| classification-service | classification-service:8000 |
| detection-service      | detection-service:8000      |
| segmentation-service   | segmentation-service:8000   |


**Access:** `http://localhost:9090`

### Grafana

Metrics visualization and dashboarding platform.

**Configuration:** `grafana/provisioning/`

**Credentials:**

- Username: `admin`
- Password: `admin`

**Pre-configured Datasource:** Prometheus at `http://prometheus:9090`

**Access:** `http://localhost:3000`

## API Reference

All prediction endpoints are accessible through Traefik at port 80.

### POST /predict/classification

Classify an image into one of 1000 ImageNet categories.

**Request:**

```bash
curl -X POST -F "file=@image.jpg" http://localhost/predict/classification
```

**Response:**

```json
{
  "label": "golden_retriever",
  "confidence": 0.9234
}
```

### POST /predict/detection

Detect objects in an image with bounding boxes.

**Request:**

```bash
curl -X POST -F "file=@image.jpg" http://localhost/predict/detection
```

**Response:**

```json
{
  "boxes": [
    {
      "x1": 100.5,
      "y1": 50.2,
      "x2": 300.8,
      "y2": 250.1,
      "label": "person",
      "confidence": 0.87
    }
  ]
}
```

### POST /predict/segmentation

Perform instance segmentation on an image.

**Request:**

```bash
curl -X POST -F "file=@image.jpg" http://localhost/predict/segmentation
```

**Response:**

```json
{
  "mask": "<base64-encoded PNG>",
  "segments_info": [
    {

      "label": "person",
      "confidence": 0.92,
      "area": 15234
    }
  ]
}
```

## Monitoring

The platform includes comprehensive observability through Prometheus metrics and Grafana dashboards.

### Prometheus Metrics

All services expose metrics at `/metrics` in Prometheus format.

**Common Metrics (all services):**


| Metric                    | Type      | Labels                            | Description         |
| ------------------------- | --------- | --------------------------------- | ------------------- |
| `request_count`           | Counter   | method, path, status, service     | Total HTTP requests |
| `request_latency_seconds` | Histogram | method, path, service             | Request latency     |
| `error_count`             | Counter   | method, path, error_type, service | Total errors        |


**Inference Metrics:**


| Metric                   | Type      | Labels         | Description                   |
| ------------------------ | --------- | -------------- | ----------------------------- |
| `inference_time_seconds` | Histogram | service        | Model inference duration      |
| `prediction_confidence`  | Histogram | service        | Model confidence scores (0-1) |
| `predicted_label_total`  | Counter   | service, label | Count per predicted label     |


**Detection/Segmentation Metrics:**


| Metric                    | Type      | Labels  | Description              |
| ------------------------- | --------- | ------- | ------------------------ |
| `bbox_count_per_image`    | Histogram | service | Bounding boxes per image |
| `segment_count_per_image` | Histogram | service | Segments per image       |


**Input Monitoring Metrics (drift detection):**


| Metric                | Type      | Labels           | Description                    |
| --------------------- | --------- | ---------------- | ------------------------------ |
| `image_width_pixels`  | Histogram | service          | Input image width              |
| `image_height_pixels` | Histogram | service          | Input image height             |
| `image_pixel_count`   | Histogram | service          | Total pixels per image         |
| `channel_mean`        | Histogram | service, channel | Per-channel (R/G/B) mean       |
| `channel_stddev`      | Histogram | service, channel | Per-channel standard deviation |


### Grafana Dashboards

Four pre-configured dashboards are automatically provisioned:

1. **Orchestrator Dashboard** (`dashboard-orchestrator.json`)
  - Request count and rate
  - Error count and rate
  - Latency percentiles (p95)
2. **Classification Dashboard** (`dashboard-classification.json`)
  - Ops metrics (requests, errors, latency)
  - Output monitoring (confidence distribution, label frequency)
  - Input monitoring (image dimensions, channel statistics)
3. **Detection Dashboard** (`dashboard-detection.json`)
  - Same as classification, plus bounding box count distribution
4. **Segmentation Dashboard** (`dashboard-segmentation.json`)
  - Same as classification, plus segment count distribution

### Accessing Monitoring


| Service           | URL                                            | Credentials   |
| ----------------- | ---------------------------------------------- | ------------- |
| Prometheus        | [http://localhost:9090](http://localhost:9090) | None          |
| Grafana           | [http://localhost:3000](http://localhost:3000) | admin / admin |
| Traefik Dashboard | [http://localhost:8080](http://localhost:8080) | None          |


## Local Setup

### Quick Start

```bash
# Clone the repository and navigate to it
cd vision_api

# Build and start all services
docker compose up --build
```

Or use the provided script:

```bash
./scripts/run_compose.sh
```

### Available Scripts


| Script                   | Description                                                  |
| ------------------------ | ------------------------------------------------------------ |
| `scripts/build.sh`       | Build Docker images (supports `REGISTRY` and `TAG` env vars) |
| `scripts/run_compose.sh` | Start the Docker Compose stack                               |
| `scripts/clean.sh`       | Clean up containers, images, and volumes                     |


### Port Mapping


| Service             | Host Port | Container Port |
| ------------------- | --------- | -------------- |
| Traefik (API)       | 80        | 80             |
| Traefik (Dashboard) | 8080      | 8080           |
| Prometheus          | 9090      | 9090           |
| Grafana             | 3000      | 3000           |


Internal services (orchestrator, inference) are not exposed to the host and communicate via Docker network.

## Configuration

### Environment Variables

**Orchestrator (`orchestrator/app/config.py`):**


| Variable                     | Default                              | Description                     |
| ---------------------------- | ------------------------------------ | ------------------------------- |
| `SERVICE_NAME`               | `ml-orchestrator`                    | Service identifier for metrics  |
| `CLASSIFICATION_SERVICE_URL` | `http://classification-service:8000` | Classification service endpoint |
| `DETECTION_SERVICE_URL`      | `http://detection-service:8000`      | Detection service endpoint      |
| `SEGMENTATION_SERVICE_URL`   | `http://segmentation-service:8000`   | Segmentation service endpoint   |
| `INFERENCE_TIMEOUT`          | `15.0`                               | Request timeout in seconds      |
| `MAX_UPLOAD_BYTES`           | `10485760`                           | Maximum upload size (10 MB)     |


**Inference Services:**


| Variable       | Service                 | Description                    |
| -------------- | ----------------------- | ------------------------------ |
| `SERVICE_NAME` | All                     | Service identifier for metrics |
| `TORCH_HOME`   | Classification          | PyTorch model cache directory  |
| `MODEL_PATH`   | Detection, Segmentation | YOLO model weights path        |


**Grafana:**


| Variable                     | Default | Description               |
| ---------------------------- | ------- | ------------------------- |
| `GF_SECURITY_ADMIN_USER`     | `admin` | Admin username            |
| `GF_SECURITY_ADMIN_PASSWORD` | `admin` | Admin password            |
| `GF_USERS_ALLOW_SIGN_UP`     | `false` | Disable user registration |


### Docker Volumes


| Volume         | Purpose                     | Used By                 |
| -------------- | --------------------------- | ----------------------- |
| `torch-cache`  | PyTorch model weights cache | Classification          |
| `yolo-weights` | YOLO model weights cache    | Detection, Segmentation |
| `grafana_data` | Grafana persistent data     | Grafana                 |


## Testing

### Unit Tests

TODO

### API Simulation

The `api_usage_simulation/` directory contains scripts for simulating realistic API usage patterns.

```bash
cd api_usage_simulation
pip install -r requirements.txt

# Run simulation for 5 minutes
python simulate_usage.py --duration 5

# Customize simulation
python simulate_usage.py \
  --duration 10 \
  --base-rate 60 \
  --pattern sine \
  --endpoint all
```

### Performance Testing

Load testing with configurable intensity levels:

```bash
cd api_usage_simulation

# Quick smoke test (2 workers, 30 requests)
python performance_tests.py --mode quick

# Standard load test (10 workers, 200 requests)
python performance_tests.py --mode standard --endpoint detection

# Stress test (20 workers, 500 requests)
python performance_tests.py --mode stress --duration 60
```

**Test Modes:**


| Mode       | Workers | Requests | Description        |
| ---------- | ------- | -------- | ------------------ |
| `quick`    | 2       | 30       | Light smoke test   |
| `standard` | 10      | 200      | Moderate load test |
| `stress`   | 20      | 500      | Heavy stress test  |


## Project Structure

```
vision_api/
├── orchestrator/              # ML Orchestrator (API gateway)
│   ├── app/
│   │   ├── main.py           # FastAPI application
│   │   ├── config.py         # Configuration
│   │   └── routes/           # API routes
│   ├── tests/                # Unit tests
│   ├── Dockerfile
│   └── requirements.txt
│
├── inference/                 # ML inference services
│   ├── classification/       # PyTorch ResNet50
│   │   ├── app/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   ├── detection/            # YOLO object detection
│   │   ├── app/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── segmentation/         # YOLO instance segmentation
│       ├── app/
│       ├── Dockerfile
│       └── requirements.txt
│
├── common/                    # Shared code
│   ├── metrics.py            # Prometheus metrics definitions
│   ├── structured_logging.py # JSON logging configuration
│   ├── input_monitoring.py   # Input drift detection metrics
│   └── schemas.py            # Shared Pydantic schemas
│
├── prometheus/               # Prometheus configuration
│   └── prometheus.yml        # Scrape config
│
├── grafana/                  # Grafana configuration
│   └── provisioning/
│       ├── datasources/      # Prometheus datasource
│       └── dashboards/       # Pre-built dashboards
│
├── traefik/                  # Traefik configuration
│   └── traefik.yml           # Static configuration
│
├── scripts/                  # Build and run scripts
│   ├── build.sh
│   ├── run_compose.sh
│   └── clean.sh
│
├── api_usage_simulation/     # Load testing tools
│   ├── simulate_usage.py     # Usage simulation
│   ├── performance_tests.py  # Load tests
│   └── requirements.txt
│
├── example_images/           # Sample images for testing
│
├── docker-compose.yml        # Service definitions
└── README.md                 # This file
```

## License

Internal use.