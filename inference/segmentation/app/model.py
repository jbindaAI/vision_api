"""Segmentation model with YOLO (Ultralytics)."""

import base64
import io
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import MODEL_PATH

_MODEL: YOLO | None = None


def load_model() -> None:
    """Load the YOLO segmentation model."""
    global _MODEL
    _MODEL = YOLO(MODEL_PATH)


def get_model() -> YOLO:
    """Get the global YOLO model instance."""
    return _MODEL


def predict(preprocessed: Dict[str, Any]) -> Dict[str, Any]:
    """Run YOLO instance segmentation inference.

    Preprocessed must contain "image" (PIL Image) and "orig_size" (H, W).
    Returns a combined mask where each pixel value is a segment ID,
    plus segments_info with details about each detected instance.
    """
    image = preprocessed["image"]
    orig_size = preprocessed["orig_size"]  # (H, W)

    results = _MODEL(image, verbose=False)
    result = results[0]

    h, w = orig_size
    combined_mask = np.zeros((h, w), dtype=np.int32)
    segments_info: List[Dict[str, Any]] = []

    if result.masks is not None and len(result.masks) > 0:
        masks_data = result.masks.data.cpu().numpy()
        boxes = result.boxes

        for idx, (mask, box) in enumerate(zip(masks_data, boxes)):
            segment_id = idx + 1

            mask_resized = np.array(
                Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            )
            binary_mask = mask_resized > 127

            combined_mask[binary_mask] = segment_id

            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            bbox = box.xyxy[0].cpu().tolist()

            segments_info.append({
                "id": segment_id,
                "label_id": class_id,
                "label_name": result.names[class_id],
                "score": confidence,
                "bbox": bbox,
            })

    pil_mask = Image.fromarray(combined_mask, mode="I")

    buf = io.BytesIO()
    pil_mask.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "mask": mask_b64,
        "segments_info": segments_info,
    }
