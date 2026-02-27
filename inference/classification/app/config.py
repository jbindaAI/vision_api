"""Configuration from environment variables for the Classification inference service."""

import os

# Directory to store a model weights
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))

# Name of the Classification service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "classification-service")

# Model version reported in responses
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
