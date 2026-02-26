"""Segmentation model with Mask2Former (Hugging Face)."""

import base64
import io
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from app.config import MODEL_ID, MODEL_VERSION

_MODEL: Any = None
_PROCESSOR: Any = None
_DEVICE: torch.device


def load_model() -> None:
    """Load the Mask2Former model and processor, set to eval mode on proper device."""
    global _MODEL, _PROCESSOR, _DEVICE
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _PROCESSOR = AutoImageProcessor.from_pretrained(MODEL_ID)
    _MODEL = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_ID)
    _MODEL = _MODEL.to(_DEVICE).eval()


def get_model() -> Mask2FormerForUniversalSegmentation:
    """Get the global Mask2Former model instance."""
    return _MODEL


def predict(preprocessed: Dict[str, Any]) -> Dict[str, Any]:
    """Run Mask2Former panoptic segmentation inference.

    Preprocessed must contain "image" (PIL Image) and "orig_size" (H, W).
    Uses the processor loaded in this module for encoding and post-processing.
    """
    image = preprocessed["image"]
    orig_size = preprocessed["orig_size"]  # (H, W)

    inputs = _PROCESSOR(images=image, return_tensors="pt")
    inputs_device = {k: v.to(_DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = _MODEL(**inputs_device)

    result = _PROCESSOR.post_process_panoptic_segmentation(
        outputs, target_sizes=[orig_size]
    )[0]
    panoptic_map = result["segmentation"]  # (H, W) integer segment IDs

    segments_info = []
    for res in result["segments_info"]:
        res["label_name"] = _MODEL.config.id2label[res["label_id"]]
        segments_info.append(res)

    map_np = panoptic_map.cpu().numpy()
    map_i32 = map_np.astype(np.int32)
    pil_mask = Image.fromarray(map_i32, mode="I")

    buf = io.BytesIO()
    pil_mask.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "mask": mask_b64,
        "segments_info": segments_info,
        "model_version": MODEL_VERSION,
    }
