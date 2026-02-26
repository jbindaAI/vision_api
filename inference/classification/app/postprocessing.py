"""Postprocessing: raw model output -> API response."""

from app.schemas import ClassificationResponse


def to_response(raw: dict) -> ClassificationResponse:
    """Convert raw model output to a ClassificationResponse.

    Args:
        raw (dict): Dictionary containing "label", "confidence", and "model_version" keys.

    Returns:
        ClassificationResponse: Pydantic response model for the API.
    """
    return ClassificationResponse(
        label=raw["label"],
        confidence=raw["confidence"],
        model_version=raw["model_version"],
    )
