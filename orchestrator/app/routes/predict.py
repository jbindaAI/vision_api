"""Prediction endpoints: forward requests to inference services."""

import logging
import uuid
import httpx
from typing import Any
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.config import ALLOWED_CONTENT_TYPES, MAX_UPLOAD_BYTES
from app.services.inference_client import call_inference
from common.metrics import ERROR_COUNT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predict", tags=["predict"])


def _get_request_id(request: Request) -> str:
    """Extract request ID from state or generate a new one.

    Args:
        request: The current request.

    Returns:
        Request ID from X-Request-ID header or a new UUID.
    """
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def _error_code(detail: Any) -> str:
    """Extract error code from HTTPException detail, or 'unknown'."""
    if isinstance(detail, dict):
        return detail.get("error", {}).get("code", "unknown")
    return "unknown"


async def _validate_request(file: UploadFile, request_id: str) -> tuple[str, bytes, str]:
    """Validate uploaded image: content type and size.

    Args:
        file: Uploaded image file.
        request_id: Request ID for error responses.

    Returns:
        Tuple of (filename, content, content_type) for building files dict.

    Raises:
        HTTPException: 400 on invalid content type or payload size.
    """
    content_type = file.content_type or ""
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "INVALID_CONTENT_TYPE", "message": f"Allowed: {ALLOWED_CONTENT_TYPES}", "request_id": request_id}},
        )
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "PAYLOAD_TOO_LARGE", "message": f"Max size: {MAX_UPLOAD_BYTES} bytes", "request_id": request_id}},
        )
    filename = file.filename or "image"
    return (filename, content, content_type)


async def _forward_predict(
    task: str,
    file: UploadFile,
    model_version: str | None,
    request_id: str,
) -> dict:
    """Validate image and POST to the inference service.

    Args:
        task: Inference task ("classification", "detection", "segmentation").
        file: Uploaded image file.
        model_version: Optional model version hint (passed to service).
        request_id: Request ID for error responses.

    Returns:
        JSON response from the inference service.

    Raises:
        HTTPException: 400 on invalid content type or payload size.
        HTTPException: 504 on timeout, 500 on internal error.
    """
    path = f"/predict/{task}"
    try:
        filename, content, content_type = await _validate_request(file, request_id)
        files = {"file": (filename, content, content_type)}
        return await call_inference(task, files)
    except HTTPException as e:
        ERROR_COUNT.labels(method="POST", path=path, error_type=_error_code(e.detail)).inc()
        raise
    except httpx.TimeoutException:
        ERROR_COUNT.labels(method="POST", path=path, error_type="MODEL_TIMEOUT").inc()
        raise HTTPException(
            status_code=504,
            detail={"error": {"code": "MODEL_TIMEOUT", "message": f"{task.capitalize()} service timeout", "request_id": request_id}},
        )
    except Exception:
        ERROR_COUNT.labels(method="POST", path=path, error_type="INTERNAL_ERROR").inc()
        logger.exception("%s inference failed", task.capitalize())
        raise HTTPException(
            status_code=500,
            detail={"error": {"code": "INTERNAL_ERROR", "message": "Internal server error", "request_id": request_id}},
        )


@router.post("/classification")
async def predict_classification(
    request: Request,
    file: UploadFile = File(...),
    model_version: str | None = Form(None),
) -> dict:
    """Run image classification via the classification inference service.

    Args:
        request: The current request (for request_id).
        file: Image file (multipart/form-data). Allowed: JPEG, PNG, WebP.
        model_version: Optional model version hint.

    Returns:
        {"label": str, "confidence": float, "model_version": str}

    Raises:
        HTTPException: 400 on validation error, 504 on timeout, 500 on internal error.
    """
    request_id = _get_request_id(request)
    return await _forward_predict("classification", file, model_version, request_id)


@router.post("/detection")
async def predict_detection(
    request: Request,
    file: UploadFile = File(...),
    model_version: str | None = Form(None),
) -> dict:
    """Run object detection via the detection inference service.

    Args:
        request: The current request (for request_id).
        file: Image file (multipart/form-data). Allowed: JPEG, PNG, WebP.
        model_version: Optional model version hint.

    Returns:
        {"boxes": [...], "model_version": str} with boxes having x1, y1, x2, y2, label, confidence.

    Raises:
        HTTPException: 400 on validation error, 504 on timeout, 500 on internal error.
    """
    request_id = _get_request_id(request)
    return await _forward_predict("detection", file, model_version, request_id)


@router.post("/segmentation")
async def predict_segmentation(
    request: Request,
    file: UploadFile = File(...),
    model_version: str | None = Form(None),
) -> dict:
    """Run semantic segmentation via the segmentation inference service.

    Args:
        request: The current request (for request_id).
        file: Image file (multipart/form-data). Allowed: JPEG, PNG, WebP.
        model_version: Optional model version hint.

    Returns:
        {"mask": str (base64), "model_version": str}

    Raises:
        HTTPException: 400 on validation error, 504 on timeout, 500 on internal error.
    """
    request_id = _get_request_id(request)
    return await _forward_predict("segmentation", file, model_version, request_id)
