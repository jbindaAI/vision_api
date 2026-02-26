"""ML Orchestrator: FastAPI app, lifespan, middleware."""

import logging
import time
import uuid

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from app.config import SERVICE_NAME
from app.routes import health, predict
from common.structured_logging import configure_logging
from common.metrics import REQUEST_COUNT, REQUEST_LATENCY_SECONDS
from common.tracing import instrument_fastapi, setup_tracing


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Configure logging, tracing, and startup; no cleanup on shutdown.

    Stateless orchestrator requires no teardown.
    """
    configure_logging(service_name=SERVICE_NAME)
    setup_tracing(service_name=SERVICE_NAME)
    yield


app = FastAPI(
    title="ML Orchestrator",
    description="API gateway for classification, detection and segmentation",
    lifespan=lifespan,
)

instrument_fastapi(app)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    """Set request ID, record latency/request metrics, and pass X-Request-ID in response."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    path = request.url.path
    method = request.method
    status = response.status_code
    REQUEST_LATENCY_SECONDS.labels(method=method, path=path).observe(elapsed)
    REQUEST_COUNT.labels(method=method, path=path, status=str(status)).inc()
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/")
async def root() -> dict[str, str]:
    """Return short service description."""
    return {
        "service": SERVICE_NAME,
        "description": "API gateway for classification, detection and segmentation",
    }


app.include_router(health.router)
app.include_router(predict.router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Return 500 JSON with standard error format for unhandled exceptions."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logging.getLogger(__name__).exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "Internal server error",
                "request_id": request_id,
            }
        },
    )
