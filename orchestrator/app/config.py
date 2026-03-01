"""Orchestrator configuration from environment variables.

Provides inference service URLs, timeouts, upload limits, and allowed
content types for the ML Orchestrator. Override via env vars for local
or custom deployments.
"""

import os

# Name of the Orchestrator service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "ml-orchestrator")

# Inference service base URLs (Docker Compose DNS or override via env)
CLASSIFICATION_SERVICE_URL = os.environ.get(
    "CLASSIFICATION_SERVICE_URL", "http://classification-service:8000"
)
DETECTION_SERVICE_URL = os.environ.get(
    "DETECTION_SERVICE_URL", "http://detection-service:8000"
)
SEGMENTATION_SERVICE_URL = os.environ.get(
    "SEGMENTATION_SERVICE_URL", "http://segmentation-service:8000"
)

# Timeout for each inference request (seconds)
INFERENCE_TIMEOUT = float(os.environ.get("INFERENCE_TIMEOUT", "15.0"))

# Max upload size (bytes), default 10MB
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", "10_485_760"))

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
