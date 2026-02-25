"""Image preprocessing for detection (YOLO)."""

from io import BytesIO
from typing import Any

from PIL import Image


def preprocess(image_bytes: bytes, content_type: str) -> Any:
    """Decode image to PIL. YOLO handles its own preprocessing internally."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return {"image": image}
