"""Image preprocessing for detection (YOLO)."""

from io import BytesIO
from typing import Dict

from PIL import Image

from common.input_monitoring import record_image_stats

SERVICE_NAME = "detection"


def preprocess(image_bytes: bytes) -> Dict[str, Image.Image]:
    """Decode image bytes to a PIL Image for object detection.

    Args:
        image_bytes (bytes): Encoded image data in bytes.

    Returns:
        Dict[str, Image]: Dictionary containing a single key "image" mapped to the decoded PIL Image in RGB mode.

    Note:
        YOLO models handle their own resizing and normalization internally.
    """
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    record_image_stats(image, SERVICE_NAME)
    return {"image": image}
