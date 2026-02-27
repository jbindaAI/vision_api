"""Postprocessing: raw model output -> API response."""

from app.schemas import ClassificationResponse
from common.metrics import PREDICTED_LABEL_COUNT, PREDICTION_CONFIDENCE

SERVICE_NAME = "classification"


def to_response(raw: dict) -> ClassificationResponse:
    """Convert raw model output to a ClassificationResponse.

    Args:
        raw (dict): Dictionary containing "label" and "confidence" keys.

    Returns:
        ClassificationResponse: Pydantic response model for the API.
    """
    PREDICTION_CONFIDENCE.labels(service=SERVICE_NAME).observe(raw["confidence"])
    PREDICTED_LABEL_COUNT.labels(service=SERVICE_NAME, label=raw["label"]).inc()

    return ClassificationResponse(
        label=raw["label"],
        confidence=raw["confidence"],
    )
