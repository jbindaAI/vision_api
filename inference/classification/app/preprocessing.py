"""Image preprocessing for classification (ResNet50)."""

from io import BytesIO
from typing import Any

from PIL import Image
from torchvision.models import ResNet50_Weights


def preprocess(image_bytes: bytes, content_type: str) -> Any:
    """Prepare image for ResNet50: decode, resize 256, center crop 224, normalize."""
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    transforms = ResNet50_Weights.IMAGENET1K_V1.transforms()
    tensor = transforms(image).unsqueeze(0)  # batch dim 1
    return {"tensor": tensor}
