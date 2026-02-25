"""Image preprocessing for segmentation (stub)."""

from typing import Any


def preprocess(image_bytes: bytes, content_type: str) -> Any:
    return {"bytes": image_bytes, "content_type": content_type}
