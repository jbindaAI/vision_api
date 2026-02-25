"""Detection postprocessing."""

from app.schemas import BoundingBox, DetectionResponse


def to_response(raw: dict) -> DetectionResponse:
    return DetectionResponse(
        boxes=[BoundingBox(**b) for b in raw["boxes"]],
        model_version=raw["model_version"],
    )
