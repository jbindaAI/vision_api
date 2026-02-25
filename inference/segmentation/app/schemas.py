"""Segmentation inference schemas."""

from pydantic import BaseModel


class SegmentationResponse(BaseModel):
    mask: str  # base64-encoded
    model_version: str
