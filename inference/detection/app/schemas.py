"""Detection inference schemas."""

from pydantic import BaseModel


class BoundingBox(BaseModel):
    """Represents a single detected bounding box.

    Attributes:
        x1 (int): Top-left x-coordinate of the bounding box.
        y1 (int): Top-left y-coordinate of the bounding box.
        x2 (int): Bottom-right x-coordinate of the bounding box.
        y2 (int): Bottom-right y-coordinate of the bounding box.
        label (str): Class label predicted for the bounding box.
        confidence (float): Confidence score for the detection.
    """
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float


class DetectionResponse(BaseModel):
    """Detection output containing all bounding boxes and model version.

    Attributes:
        boxes (list[BoundingBox]): List of detected bounding boxes.
        model_version (str): Version of the detection model used.
    """
    boxes: list[BoundingBox]
    model_version: str
