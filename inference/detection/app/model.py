"""Detection model with Ultralytics YOLO."""

import os
from typing import Any

from ultralytics import YOLO

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")
MODEL_PATH = os.environ.get("MODEL_PATH", "yolov8n.pt")
CONF_THRESH = float(os.environ.get("CONF_THRESH", "0.25"))

# COCO 80 classes
COCO_CLASSES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet",
    "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

_model: Any = None


def load_model() -> None:
    """Load YOLO model once at startup."""
    global _model
    _model = YOLO(MODEL_PATH)


def get_model():
    return _model


def predict(preprocessed: Any) -> dict[str, Any]:
    """Run YOLO inference. Returns dict with boxes, model_version."""
    image = preprocessed["image"]
    results = _model(image, conf=CONF_THRESH, verbose=False)
    boxes_list = []
    if results and len(results) > 0:
        r = results[0]
        if r.boxes is not None:
            for i in range(len(r.boxes)):
                xyxy = r.boxes.xyxy[i].cpu().numpy()
                conf = float(r.boxes.conf[i].cpu().item())
                cls_id = int(r.boxes.cls[i].cpu().item())
                label = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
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
