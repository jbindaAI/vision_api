"""Structured JSON logging with required fields per observability spec."""

from typing import Any
import logging
import json
import sys


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with service_name, request_id, etc."""

    def __init__(self, service_name: str, **kwargs: Any) -> None:
        """Initialize formatter with optional service name.

        Args:
            service_name: Name of a service.
            **kwargs: Passed to logging.Formatter.
        """
        super().__init__(**kwargs)
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        """Emit a single-line JSON string for the log record.

        Args:
            record: Log record to format.

        Returns:
            JSON string with timestamp, level, message, service_name, and optional
            request_id, model_version, latency_ms, status_code.
        """
        log_dict: dict[str, Any] = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "message": record.getMessage(),
            "service_name": self.service_name,
        }
        if hasattr(record, "request_id") and record.request_id:
            log_dict["request_id"] = record.request_id
        if hasattr(record, "model_version") and record.model_version:
            log_dict["model_version"] = record.model_version
        if hasattr(record, "latency_ms") and record.latency_ms is not None:
            log_dict["latency_ms"] = record.latency_ms
        if hasattr(record, "status_code") and record.status_code is not None:
            log_dict["status_code"] = record.status_code
        # Extra attributes (e.g. from structlog-style extra=)
        for key, value in record.__dict__.items():
            if key not in (
                "name", "msg", "args", "created", "filename", "funcName",
                "levelname", "levelno", "lineno", "module", "msecs",
                "pathname", "process", "processName", "relativeCreated",
                "stack_info", "exc_info", "exc_text", "thread", "threadName",
                "message", "taskName", "request_id", "model_version",
                "latency_ms", "status_code",
            ) and value is not None:
                log_dict[key] = value
        return json.dumps(log_dict)


def configure_logging(
    service_name: str,
    level: str | int = logging.INFO,
) -> None:
    """Configure root logger with structured JSON output to stdout.

    Args:
        service_name: Name of a service..
        level: Log level (default INFO).
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredJsonFormatter(service_name=service_name))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
