"""Health check endpoint."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness and readiness probe for Kubernetes.

    Returns:
        {"status": "ok"} if the service is healthy.
    """
    return {"status": "ok"}
