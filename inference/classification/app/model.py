"""Model loading and inference with Torchvision ResNet50."""

import os
from typing import Any

import torch
from torchvision.models import ResNet50_Weights, resnet50

MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1.0.0")

_model: Any = None
_weights: Any = None
_device: torch.device


def load_model() -> None:
    """Load ResNet50 once at startup."""
    global _model, _weights, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _weights = ResNet50_Weights.IMAGENET1K_V1
    _model = resnet50(weights=_weights)
    _model = _model.to(_device).eval()


def get_model():
    return _model


def predict(preprocessed: Any) -> dict[str, Any]:
    """Run inference. Returns dict with label, confidence, model_version."""
    tensor = preprocessed["tensor"].to(_device)
    with torch.no_grad():
        logits = _model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    idx = int(torch.argmax(probs).item())
    confidence = float(probs[idx].item())
    label = _weights.meta["categories"][idx]
    return {
        "label": label,
        "confidence": confidence,
        "model_version": MODEL_VERSION,
    }
