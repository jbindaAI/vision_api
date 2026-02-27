"""Orchestrator request/response schemas."""

from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    """Response schema for image classification predictions."""

    label: str
    confidence: float


class BoundingBox(BaseModel):
    """A single detected object bounding box with coordinates and metadata."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    confidence: float


class DetectionResponse(BaseModel):
    """Response schema for object detection predictions."""

    boxes: list[BoundingBox]


class SegmentationResponse(BaseModel):
    """Response schema for image segmentation predictions."""

    mask: str  # base64-encoded
