"""Segmentation model stub."""

import base64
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
    # Stub: return a tiny base64 mask (1x1 pixel)
    dummy_mask_b64 = base64.b64encode(b"\x00").decode("ascii")
    return {
        "mask": dummy_mask_b64,
        "model_version": MODEL_VERSION,
    }
