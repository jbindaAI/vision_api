"""Health check endpoint."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Container health probe.

    Returns:
        {"status": "ok"} if the service is healthy.
    """
    return {"status": "ok"}
