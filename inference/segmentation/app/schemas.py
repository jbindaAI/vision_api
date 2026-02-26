"""Segmentation inference schemas."""

from pydantic import BaseModel


class SegmentationResponse(BaseModel):
    """Response schema for the segmentation inference endpoint.

    Attributes:
        mask (str): Segmentation mask, base64-encoded PNG image.
        model_version (str): Model version identifier.
    """
    mask: str  # base64-encoded
    model_version: str
