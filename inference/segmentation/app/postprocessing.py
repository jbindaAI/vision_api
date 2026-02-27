"""Segmentation postprocessing: wrap raw prediction dict into API response."""

from app.schemas import SegmentationResponse
from common.metrics import PREDICTED_LABEL_COUNT, SEGMENT_COUNT

SERVICE_NAME = "segmentation"


def to_response(raw: dict) -> SegmentationResponse:
    """Wrap raw prediction dict into SegmentationResponse."""
    segments = raw["segments_info"]
    SEGMENT_COUNT.labels(service=SERVICE_NAME).observe(len(segments))
    for seg in segments:
        if "label" in seg:
            PREDICTED_LABEL_COUNT.labels(service=SERVICE_NAME, label=seg["label"]).inc()

    return SegmentationResponse(
        mask=raw["mask"],
        segments_info=segments,
    )
