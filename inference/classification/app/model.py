"""Model loading and inference (stub)."""

import os
from typing import Any

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

_model: Any = None


def load_model() -> None:
    """Load model once at startup. PyTorch/other backend later."""
    global _model
    _model = "stub"


def get_model():
    return _model


def predict(preprocessed: Any) -> dict[str, Any]:
    """Run inference. Returns dict with label, confidence, model_version."""
    # Stub: return fixed prediction
    return {
        "label": "cat",
        "confidence": 0.97,
        "model_version": MODEL_VERSION,
    }
