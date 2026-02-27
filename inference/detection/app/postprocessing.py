"""Detection postprocessing."""

from app.schemas import BoundingBox, DetectionResponse
from common.metrics import BBOX_COUNT, PREDICTED_LABEL_COUNT, PREDICTION_CONFIDENCE

SERVICE_NAME = "detection"


def to_response(raw: dict) -> DetectionResponse:
    """Convert raw dict output from model to DetectionResponse.

    Args:
        raw (dict): Raw output containing "boxes" (list of dict).

    Returns:
        DetectionResponse: Parsed detection response with bounding boxes.
    """
    boxes = raw["boxes"]
    BBOX_COUNT.labels(service=SERVICE_NAME).observe(len(boxes))
    for box in boxes:
        PREDICTED_LABEL_COUNT.labels(service=SERVICE_NAME, label=box["label"]).inc()
        PREDICTION_CONFIDENCE.labels(service=SERVICE_NAME).observe(box["confidence"])

    return DetectionResponse(
        boxes=[BoundingBox(**b) for b in boxes],
    )
