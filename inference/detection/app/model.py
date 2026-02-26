"""Detection model with Ultralytics YOLO."""

from typing import Any

import torch
from ultralytics import YOLO

from app.config import CONF_THRESH, MODEL_PATH, MODEL_VERSION


_MODEL: Any = None
_DEVICE: torch.device


def load_model() -> None:
    """Loads the YOLO model into memory for inference.

    This function initializes the YOLO detection model specified by the
    MODEL_PATH, selects the appropriate device (GPU if available, otherwise CPU),
    and stores the model and device reference globally for later inference use.
    Intended to be called once at application startup.

    Returns:
        None
    """
    global _MODEL, _WEIGHTS, _DEVICE
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL = YOLO(MODEL_PATH)


def get_model() -> YOLO:
    """Get the loaded YOLO detection model instance.

    Returns:
        YOLO: The loaded YOLO model instance stored in memory, or None if the model has not been loaded.
    """
    return _MODEL


def predict(preprocessed: Any) -> dict[str, Any]:
    """Run YOLO inference and return detected boxes and model version.

    Args:
        preprocessed (Any): A dictionary containing the preprocessed input data.
            Must include the key "image" with image data to be passed to the model.

    Returns:
        dict[str, Any]: A dictionary with:
            - "boxes": List[dict], each dict contains keys:
                - "x1": int, top-left x-coordinate of the bounding box
                - "y1": int, top-left y-coordinate of the bounding box
                - "x2": int, bottom-right x-coordinate of the bounding box
                - "y2": int, bottom-right y-coordinate of the bounding box
                - "label": str, predicted class label
                - "confidence": float, confidence score for the detection
            - "model_version": str, version of the model used for inference
    """
    image = preprocessed["image"]
    results = _MODEL(image, conf=CONF_THRESH, verbose=False, device=_DEVICE)
    boxes_list = []
    if results and len(results) > 0:
        r = results[0]
        if r.boxes is not None:
            for i in range(len(r.boxes)):
                xyxy = r.boxes.xyxy[i].cpu().numpy()
                conf = float(r.boxes.conf[i].cpu().item())
                cls_id = int(r.boxes.cls[i].cpu().item())
                label = r.names[cls_id] if cls_id >= 0 else f"class_{cls_id}"
                boxes_list.append({
                    "x1": int(xyxy[0]),
                    "y1": int(xyxy[1]),
                    "x2": int(xyxy[2]),
                    "y2": int(xyxy[3]),
                    "label": label,
                    "confidence": conf,
                })
    return {
        "boxes": boxes_list,
        "model_version": MODEL_VERSION,
    }
