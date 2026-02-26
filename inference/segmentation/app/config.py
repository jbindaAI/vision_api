"""Configuration from environment variables for the Segmentation inference service."""

import os

# Name of the Segmentation service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "segmentation-service")

# Model version reported in responses
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

# Hugging Face model ID for SegFormer
MODEL_ID = os.environ.get(
    "MODEL_ID", "nvidia/segformer-b0-finetuned-ade-512-512"
)

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
