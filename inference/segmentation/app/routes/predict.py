"""Prediction endpoint: accept image, run segmentation, return mask JSON."""

import logging
import time

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import ALLOWED_CONTENT_TYPES
from app.model import predict
from app.postprocessing import to_response
from app.preprocessing import preprocess
from app.schemas import SegmentationResponse
from common.metrics import (
    ERROR_COUNT,
    INFERENCE_TIME_SECONDS,
    REQUEST_COUNT,
    REQUEST_LATENCY_SECONDS,
)

router = APIRouter(tags=["predict"])

SERVICE_NAME = "segmentation"


@router.post("/predict", response_model=SegmentationResponse)
async def predict_endpoint(
    file: UploadFile = File(...),
) -> SegmentationResponse:
    """Accept image, preprocess, run inference, return segmentation mask.

    Args:
        file: Image file (multipart/form-data). Allowed: JPEG, PNG, WebP.

    Returns:
        {"mask": str (base64-encoded), "segments_info": [...]}

    Raises:
        HTTPException: 400 on invalid content type, 500 on internal error.
    """
    path = "/predict"

    ct = file.content_type or ""
    if ct not in ALLOWED_CONTENT_TYPES:
        ERROR_COUNT.labels(method="POST", path=path, error_type="INVALID_CONTENT_TYPE", service=SERVICE_NAME).inc()
        raise HTTPException(400, detail="Invalid content type")

    try:
        start = time.perf_counter()
        content = await file.read()
        preprocessed = preprocess(content)
        inf_start = time.perf_counter()
        raw = predict(preprocessed)
        INFERENCE_TIME_SECONDS.labels(service=SERVICE_NAME).observe(time.perf_counter() - inf_start)
        response = to_response(raw)
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY_SECONDS.labels(method="POST", path=path, service=SERVICE_NAME).observe(elapsed)
        REQUEST_COUNT.labels(method="POST", path=path, status="200", service=SERVICE_NAME).inc()
        return response
    except Exception:
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY_SECONDS.labels(method="POST", path=path, service=SERVICE_NAME).observe(elapsed)
        REQUEST_COUNT.labels(method="POST", path=path, status="500", service=SERVICE_NAME).inc()
        ERROR_COUNT.labels(method="POST", path=path, error_type="INTERNAL_ERROR", service=SERVICE_NAME).inc()
        logging.getLogger(__name__).exception("Segmentation failed")
        raise HTTPException(500, detail="Internal error")
