"""Classification inference service: FastAPI app."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from prometheus_client import make_asgi_app

from app.config import SERVICE_NAME
from app.model import load_model
from app.routes import health, predict
from common.structured_logging import configure_logging
from common.tracing import instrument_fastapi, setup_tracing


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


@app.get("/")
async def root() -> dict[str, str]:
    """Return short service description."""
    return {
        "service": SERVICE_NAME,
        "description": "Image classification inference API",
    }


app.include_router(health.router)
app.include_router(predict.router)
