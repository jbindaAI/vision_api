"""Configuration from environment variables for the Detection inference service."""

import os

# Directory to store ultralytics configs
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.expanduser("~/.ultralytics"))

# Name of the Detection service
SERVICE_NAME = os.environ.get("SERVICE_NAME", "detection-service")

# Model version reported in responses
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

# Path to YOLO model weights
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.expanduser("~/.ultralytics/weights/yolo26n.pt"))

# Confidence threshold for detections
CONF_THRESH = float(os.environ.get("CONF_THRESH", "0.25"))

# Allowed image content types
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
