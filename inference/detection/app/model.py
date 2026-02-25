"""Detection model stub."""

import os
from typing import Any

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")
_model: Any = None


def load_model() -> None:
    global _model
    _model = "stub"


def get_model():
    return _model


def predict(preprocessed: Any) -> dict[str, Any]:
    return {
        "boxes": [
            {"x1": 10, "y1": 20, "x2": 200, "y2": 220, "label": "car", "confidence": 0.92}
        ],
        "model_version": MODEL_VERSION,
    }
