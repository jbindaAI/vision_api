"""Segmentation postprocessing."""

from app.schemas import SegmentationResponse


def to_response(raw: dict) -> SegmentationResponse:
    return SegmentationResponse(
        mask=raw["mask"],
        model_version=raw["model_version"],
    )
