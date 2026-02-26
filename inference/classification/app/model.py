"""Model loading and inference with Torchvision ResNet50."""

from typing import Any, Dict

import torch
from torchvision.models import ResNet50_Weights, resnet50

from app.config import MODEL_VERSION

_MODEL: Any = None
_WEIGHTS: Any = None
_DEVICE: torch.device


def load_model() -> None:
    """Load the ResNet50 model and weights into memory.

    Loads the Torchvision ResNet50 model using pretrained ImageNet weights
    and sets it to evaluation mode. Selects the device (GPU if available,
    otherwise CPU) for inference and stores the model, weights, and device
    globally.

    This function should be called once at application startup.

    Returns:
        None
    """
    global _MODEL, _WEIGHTS, _DEVICE
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _WEIGHTS = ResNet50_Weights.IMAGENET1K_V1
    _MODEL = resnet50(weights=_WEIGHTS)
    _MODEL = _MODEL.to(_DEVICE).eval()


def get_model() -> torch.nn.Module:
    """Returns the loaded ResNet50 model instance.

    Returns:
        torch.nn.Module: The loaded ResNet50 model, or None if not loaded.
    """
    return _MODEL


def predict(preprocessed: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Run inference on a preprocessed image and return the prediction result.

    Runs a forward pass using the loaded ResNet50 model on the provided preprocessed
    image tensor, computes the softmax probabilities, and determines the top predicted 
    label and its associated confidence score. Also attaches the current model version
    to the response.

    Args:
        preprocessed (Dict[str, torch.Tensor]): Dictionary containing the preprocessed 
            image tensor under the key "tensor".

    Returns:
        Dict[str, Any]: A dictionary with the following keys:
            - "label" (str): The predicted class label.
            - "confidence" (float): The probability/confidence for the predicted label.
            - "model_version" (str): The version of the model used for prediction.
    """
    tensor = preprocessed["tensor"].to(_DEVICE)
    with torch.no_grad():
        logits = _MODEL(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    idx = int(torch.argmax(probs).item())
    confidence = float(probs[idx].item())
    label = _WEIGHTS.meta["categories"][idx]
    return {
        "label": label,
        "confidence": confidence,
        "model_version": MODEL_VERSION,
    }
