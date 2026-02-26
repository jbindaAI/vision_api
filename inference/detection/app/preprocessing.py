"""Image preprocessing for detection (YOLO)."""

from typing import Dict
from io import BytesIO

from PIL import Image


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
    return {"image": image}
