"""Prometheus metric definitions for orchestrator and inference services.

Common metrics: request_count, request_latency_seconds, error_count.
Inference-only: inference_time_seconds, gpu_utilization.
Output monitoring: prediction_confidence, predicted_label, bbox_count, segment_count.
Input monitoring: image dimensions, channel statistics.
"""

from prometheus_client import Counter, Gauge, Histogram

# --- Common metrics (orchestrator + inference) ---

REQUEST_COUNT = Counter(
    "request_count",
    "Total HTTP requests",
    ["method", "path", "status", "service"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "request_latency_seconds",
    "Request latency in seconds",
    ["method", "path", "service"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

ERROR_COUNT = Counter(
    "error_count",
    "Total errors",
    ["method", "path", "error_type", "service"],
)

# --- Inference-only (register in inference services) ---

INFERENCE_TIME_SECONDS = Histogram(
    "inference_time_seconds",
    "Inference duration in seconds",
    ["service"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

# --- Output monitoring metrics (inference layer) ---

PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence",
    "Model prediction confidence",
    ["service"],
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)

PREDICTED_LABEL_COUNT = Counter(
    "predicted_label_total",
    "Count of predictions per label",
    ["service", "label"],
)

BBOX_COUNT = Histogram(
    "bbox_count_per_image",
    "Bounding boxes detected per image",
    ["service"],
    buckets=(0, 1, 2, 5, 10, 20, 50, 100),
)

SEGMENT_COUNT = Histogram(
    "segment_count_per_image",
    "Segments detected per image",
    ["service"],
    buckets=(0, 1, 2, 5, 10, 20, 50, 100),
)

# --- Input monitoring metrics (inference layer) ---

IMAGE_WIDTH = Histogram(
    "image_width_pixels",
    "Input image width in pixels",
    ["service"],
    buckets=(64, 128, 256, 512, 1024, 2048, 4096),
)

IMAGE_HEIGHT = Histogram(
    "image_height_pixels",
    "Input image height in pixels",
    ["service"],
    buckets=(64, 128, 256, 512, 1024, 2048, 4096),
)

IMAGE_PIXEL_COUNT = Histogram(
    "image_pixel_count",
    "Total pixel count per image",
    ["service"],
    buckets=(1e4, 1e5, 5e5, 1e6, 2e6, 4e6, 8e6, 16e6),
)

CHANNEL_MEAN = Histogram(
    "channel_mean",
    "Per-channel pixel mean (0-255)",
    ["service", "channel"],
    buckets=(0, 32, 64, 96, 128, 160, 192, 224, 255),
)

CHANNEL_STDDEV = Histogram(
    "channel_stddev",
    "Per-channel pixel standard deviation",
    ["service", "channel"],
    buckets=(0, 10, 20, 30, 40, 50, 60, 70, 80),
)
