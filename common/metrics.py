"""Prometheus metric definitions for orchestrator and inference services.

Common metrics: request_count, request_latency_seconds, error_count.
Inference-only: inference_time_seconds, gpu_utilization.
"""

from prometheus_client import Counter, Gauge, Histogram, Info

# --- Common metrics (orchestrator + inference) ---

REQUEST_COUNT = Counter(
    "request_count",
    "Total HTTP requests",
    ["method", "path", "status"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "request_latency_seconds",
    "Request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

ERROR_COUNT = Counter(
    "error_count",
    "Total errors",
    ["method", "path", "error_type"],
)

MEMORY_USAGE_BYTES = Gauge(
    "memory_usage_bytes",
    "Process memory usage in bytes",
)

CPU_USAGE_SECONDS = Gauge(
    "cpu_usage_seconds_total",
    "Process CPU time in seconds",
)

MODEL_VERSION_INFO = Info(
    "model_version",
    "Model version label",
)

# --- Inference-only (register in inference services) ---

def inference_time_histogram() -> Histogram:
    """Create inference_time histogram for inference services.

    Returns:
        Histogram for inference duration in seconds.
    """
    return Histogram(
        "inference_time_seconds",
        "Inference duration in seconds",
        buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    )


def gpu_utilization_gauge() -> Gauge:
    """Create GPU utilization gauge for GPU-backed inference.

    Returns:
        Gauge for GPU utilization (0-1 or percentage).
    """
    return Gauge(
        "gpu_utilization",
        "GPU utilization (0-1 or percentage)",
    )
