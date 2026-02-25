"""Image preprocessing for segmentation (SegFormer)."""

from io import BytesIO
from typing import Any

from PIL import Image


def preprocess(image_bytes: bytes, content_type: str) -> Any:
    """Decode image, run SegformerImageProcessor. Returns inputs + orig_size."""
    from app import model as model_module
    processor = model_module._processor
    if processor is None:
        raise RuntimeError("Model not loaded: processor unavailable")
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    orig_size = (image.size[1], image.size[0])  # (H, W)
    inputs = processor(images=image, return_tensors="pt")
    return {"inputs": inputs, "orig_size": orig_size}
