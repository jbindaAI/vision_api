"""Postprocessing: raw model output -> API response."""

from app.schemas import ClassificationResponse


def to_response(raw: dict) -> ClassificationResponse:
    return ClassificationResponse(
        label=raw["label"],
        confidence=raw["confidence"],
        model_version=raw["model_version"],
    )
