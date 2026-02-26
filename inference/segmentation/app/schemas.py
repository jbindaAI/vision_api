"""Segmentation inference schemas."""

from pydantic import BaseModel
from typing import Any, List


class SegmentationResponse(BaseModel):
    """
    Schema representing the response returned by the segmentation inference endpoint.

    Fields:
        mask (str): The segmentation mask as a base64-encoded PNG image.
        segments_info (List[Any]): Information about each segment in the mask.
        model_version (str): Identifier for the model version used to produce the prediction.
    """
    mask: str  # base64-encoded
    segments_info: List[Any]
    model_version: str
