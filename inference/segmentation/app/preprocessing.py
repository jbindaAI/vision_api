"""Image preprocessing for segmentation: decode to PIL Image."""

from io import BytesIO
from typing import Any, Dict

from PIL import Image


def preprocess(image_bytes: bytes) -> Dict[str, Any]:
    """Load image bytes into a PIL Image and return it with original size.

    Args:
        image_bytes: Raw image bytes.
        content_type: Content type (e.g. image/jpeg); used for API consistency.

    Returns:
        Dict with "image" (PIL Image, RGB) and "orig_size" ((height, width)).
    """
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    orig_size = (image.size[1], image.size[0])  # (H, W)
    return {"image": image, "orig_size": orig_size}
