"""Configuration from environment variables for the Segmentation inference service."""

import os

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

# Name of the Segmentation service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "segmentation-service")

# Model version reported in responses
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

# Hugging Face model ID for Mask2Former
MODEL_ID = os.environ.get(
    "MODEL_ID", "facebook/mask2former-swin-base-coco-panoptic"
)

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
