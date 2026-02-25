"""Segmentation model with SegFormer (Hugging Face)."""

import base64
import io
import os
from typing import Any

import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")
MODEL_ID = os.environ.get("MODEL_ID", "nvidia/segformer-b0-finetuned-ade-512-512")

_processor: Any = None
_model: Any = None
_device: torch.device


def load_model() -> None:
    """Load SegFormer processor and model once at startup."""
    global _processor, _model, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _processor = SegformerImageProcessor.from_pretrained(MODEL_ID)
    _model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID)
    _model = _model.to(_device).eval()


def get_model():
    return _model


def predict(preprocessed: Any) -> dict[str, Any]:
    """Run SegFormer inference. Returns dict with base64 mask, model_version."""
    inputs = preprocessed["inputs"]
    orig_size = preprocessed.get("orig_size")  # (H, W)

    pixel_values = inputs["pixel_values"].to(_device)
    with torch.no_grad():
        outputs = _model(pixel_values=pixel_values)

    # logits: [1, num_labels, h, w]
    logits = outputs.logits
    mask = logits.argmax(dim=1).squeeze(0).cpu().byte().numpy()  # HxW uint8
    pil_mask = Image.fromarray(mask, mode="L")

    if orig_size is not None:
        pil_mask = pil_mask.resize((orig_size[1], orig_size[0]), Image.NEAREST)

    buf = io.BytesIO()
    pil_mask.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "mask": mask_b64,
        "model_version": MODEL_VERSION,
    }
