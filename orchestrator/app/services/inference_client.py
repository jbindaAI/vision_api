"""HTTP client for inference services with timeout and error handling."""

from typing import Any
import logging
import httpx

from app.config import (
    CLASSIFICATION_SERVICE_URL,
    SEGMENTATION_SERVICE_URL,
    DETECTION_SERVICE_URL,
    INFERENCE_TIMEOUT,
)

logger = logging.getLogger(__name__)

SERVICE_URLS = {
    "classification": CLASSIFICATION_SERVICE_URL.rstrip("/"),
    "segmentation": SEGMENTATION_SERVICE_URL.rstrip("/"),
    "detection": DETECTION_SERVICE_URL.rstrip("/")
}


async def call_inference(
    task: str,
    files: dict[str, tuple[str, bytes, str]],
    timeout: float | None = None,
) -> dict[str, Any]:
    """POST multipart/form-data to the inference service /predict endpoint.

    Args:
        task: One of "classification", "detection", or "segmentation".
        files: Dict of form field name to (filename, content, content_type).
        timeout: Request timeout in seconds. Uses INFERENCE_TIMEOUT if None.

    Returns:
        Parsed JSON response from the inference service.

    Raises:
        ValueError: When task is unknown.
        httpx.TimeoutException: On inference timeout (map to 504).
        httpx.HTTPStatusError: On 4xx/5xx from inference service.
    """
    base = SERVICE_URLS.get(task)
    if not base:
        raise ValueError(f"Unknown task: {task}")
    url = f"{base}/predict"
    t = timeout if timeout is not None else INFERENCE_TIMEOUT

    async with httpx.AsyncClient(timeout=t) as client:
        response = await client.post(url, files=files)
        response.raise_for_status()
        return response.json()
