"""Classification inference service: FastAPI app."""

import logging
import os
import time
import uuid

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from app.model import load_model, predict
from app.postprocessing import to_response
from app.preprocessing import preprocess
from app.schemas import ClassificationResponse
from common.structured_logging import configure_logging
from common.metrics import (
    ERROR_COUNT,
    REQUEST_COUNT,
    REQUEST_LATENCY_SECONDS,
    inference_time_histogram,
)
from prometheus_client import make_asgi_app

from common.tracing import instrument_fastapi, setup_tracing

SERVICE_NAME = os.environ.get("SERVICE_NAME", "classification-service")
INFERENCE_TIME = inference_time_histogram()

ALLOWED = {"image/jpeg", "image/png", "image/webp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure logging, tracing, and load model at startup."""
    configure_logging(service_name=SERVICE_NAME)
    setup_tracing(service_name=SERVICE_NAME)
    load_model()
    yield


app = FastAPI(title="Classification Inference", lifespan=lifespan)
instrument_fastapi(app)
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


@app.middleware("http")
async def request_id(request: Request, call_next):
    """Propagate or generate X-Request-ID and add it to response headers."""
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


@app.post("/predict", response_model=ClassificationResponse)
async def predict_endpoint(
    request: Request,
    file: UploadFile = File(...),
) -> ClassificationResponse:
    """Accept image, preprocess, run inference, return classification JSON.

    Args:
        request: The current request.
        file: Image file (multipart/form-data). Allowed: JPEG, PNG, WebP.

    Returns:
        {"label": str, "confidence": float, "model_version": str}

    Raises:
        HTTPException: 400 on invalid content type, 500 on internal error.
    """
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    path = "/predict"
    start = time.perf_counter()
    try:
        ct = file.content_type or ""
        if ct not in ALLOWED:
            ERROR_COUNT.labels(method="POST", path=path, error_type="INVALID_CONTENT_TYPE").inc()
            raise HTTPException(400, detail="Invalid content type")
        content = await file.read()
        preprocessed = preprocess(content, ct)
        inf_start = time.perf_counter()
        raw = predict(preprocessed)
        INFERENCE_TIME.observe(time.perf_counter() - inf_start)
        response = to_response(raw)
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY_SECONDS.labels(method="POST", path=path).observe(elapsed)
        REQUEST_COUNT.labels(method="POST", path=path, status="200").inc()
        return response
    except HTTPException:
        raise
    except Exception as e:
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY_SECONDS.labels(method="POST", path=path).observe(elapsed)
        REQUEST_COUNT.labels(method="POST", path=path, status="500").inc()
        ERROR_COUNT.labels(method="POST", path=path, error_type="INTERNAL_ERROR").inc()
        logging.getLogger(__name__).exception("Classification failed")
        raise HTTPException(500, detail="Internal error")
    finally:
        pass


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness and readiness probe for Kubernetes."""
    return {"status": "ok"}
