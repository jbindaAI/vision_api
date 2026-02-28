"""Configuration from environment variables for the Segmentation inference service."""

import os

# Directory to store ultralytics configs
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.expanduser("~/.ultralytics"))

# Name of the Segmentation service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "segmentation-service")

# YOLO model path (will auto-download if not present)
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.expanduser("~/.ultralytics/weights/yolo26n-seg.pt"))

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
