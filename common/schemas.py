"""Pydantic models for standardized error responses.

All API errors follow {"error": {"code", "message", "request_id"}}.
"""

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Nested error payload per API contract.

    Attributes:
        code: Machine-readable error code (e.g. MODEL_TIMEOUT, VALIDATION_ERROR).
        message: Human-readable error message.
        request_id: Optional request correlation ID for tracing.
    """

    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error message")
    request_id: str | None = Field(None, description="Request correlation ID")


class ErrorResponse(BaseModel):
    """Top-level error response wrapper.

    Attributes:
        error: Inner ErrorDetail with code, message, request_id.
    """

    error: ErrorDetail
