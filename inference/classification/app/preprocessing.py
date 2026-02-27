"""Image preprocessing for classification (ResNet50)."""

from io import BytesIO
from typing import Dict

import torch
from PIL import Image
from torchvision.models import ResNet50_Weights

from common.input_monitoring import record_image_stats

SERVICE_NAME = "classification"


def preprocess(image_bytes: bytes) -> Dict[str, torch.Tensor]:
    """Preprocess an image for ResNet50 inference.

    Decodes the given image bytes, converts to RGB, resizes to 256 pixels on the shortest side,
    center crops to 224x224, and normalizes using ImageNet statistics. Returns a tensor suitable
    for input to ResNet50 with a batch dimension.

    Args:
        image_bytes (bytes): The image data as raw bytes.

    Returns:
        Dict[str, torch.Tensor]: A dictionary containing the preprocessed image tensor under the key "tensor".
    """
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    record_image_stats(image, SERVICE_NAME)
    transforms = ResNet50_Weights.IMAGENET1K_V1.transforms()
    tensor = transforms(image).unsqueeze(0)  # batch dim 1
    return {"tensor": tensor}
