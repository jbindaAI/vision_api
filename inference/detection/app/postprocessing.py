"""Detection postprocessing."""

from app.schemas import BoundingBox, DetectionResponse


def to_response(raw: dict) -> DetectionResponse:
    """Convert raw dict output from model to DetectionResponse.

    Args:
        raw (dict): Raw output containing "boxes" (list of dict) and "model_version" (str).

    Returns:
        DetectionResponse: Parsed detection response with bounding boxes and model version.
    """
    return DetectionResponse(
        boxes=[BoundingBox(**b) for b in raw["boxes"]],
        model_version=raw["model_version"],
    )
