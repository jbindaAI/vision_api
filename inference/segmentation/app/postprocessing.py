"""Segmentation postprocessing: wrap raw prediction dict into API response."""

from app.schemas import SegmentationResponse


def to_response(raw: dict) -> SegmentationResponse:
    """Wrap raw prediction dict into SegmentationResponse."""
    return SegmentationResponse(
        mask=raw["mask"],
        segments_info=raw["segments_info"],
        model_version=raw["model_version"],
    )
