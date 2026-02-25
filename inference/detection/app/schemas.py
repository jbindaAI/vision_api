"""Detection inference schemas."""

from pydantic import BaseModel


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float


class DetectionResponse(BaseModel):
    boxes: list[BoundingBox]
    model_version: str
