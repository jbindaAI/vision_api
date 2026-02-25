"""Image preprocessing for classification."""

from typing import Any

# Stub: when using real models (e.g. torchvision), resize/normalize here
# For stub we just validate that we have image bytes


def preprocess(image_bytes: bytes, content_type: str) -> Any:
    """Prepare image for model input. Returns opaque input for model.predict."""
    return {"bytes": image_bytes, "content_type": content_type}
