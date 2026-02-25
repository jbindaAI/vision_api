"""OpenTelemetry setup for distributed tracing."""

import os
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def setup_tracing(
    service_name: str,
    otlp_endpoint: str | None = None,
) -> None:
    """Configure OpenTelemetry trace provider and optional OTLP export.

    Args:
        service_name: Override for SERVICE_NAME env. Uses get_service_name() if None.
        otlp_endpoint: OTLP HTTP endpoint. Uses OTEL_EXPORTER_OTLP_ENDPOINT env if None.
    """
    name = service_name
    resource = Resource.create({"service.name": name})
    provider = TracerProvider(resource=resource)

    endpoint = otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))

    trace.set_tracer_provider(provider)


def instrument_fastapi(app: Any) -> None:
    """Apply FastAPI auto-instrumentation for distributed tracing.

    Args:
        app: The FastAPI application instance.
    """
    FastAPIInstrumentor.instrument_app(app)
