"""Input monitoring: record image statistics for data drift detection."""

import numpy as np
from PIL import Image

from common.metrics import (
    CHANNEL_MEAN,
    CHANNEL_STDDEV,
    IMAGE_HEIGHT,
    IMAGE_PIXEL_COUNT,
    IMAGE_WIDTH,
)


def record_image_stats(image: Image.Image, service: str) -> None:
    """Record input image statistics for monitoring.

    Captures dimension metrics (width, height, pixel count) and per-channel
    statistics (mean, stddev) for RGB images. These metrics enable detection
    of input data drift over time.

    Args:
        image: PIL Image in RGB mode.
        service: Service name label for metrics (e.g., "classification").
    """
    w, h = image.size
    IMAGE_WIDTH.labels(service=service).observe(w)
    IMAGE_HEIGHT.labels(service=service).observe(h)
    IMAGE_PIXEL_COUNT.labels(service=service).observe(w * h)

    arr = np.array(image, dtype=np.float32)
    for i, channel in enumerate(["R", "G", "B"]):
        CHANNEL_MEAN.labels(service=service, channel=channel).observe(
            float(arr[:, :, i].mean())
        )
        CHANNEL_STDDEV.labels(service=service, channel=channel).observe(
            float(arr[:, :, i].std())
        )
