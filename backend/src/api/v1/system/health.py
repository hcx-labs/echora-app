"""``GET /system/health``."""

from __future__ import annotations

from backend.api.endpoint import Endpoint
from backend.api.responses import ResponseModel


class HealthStatus(ResponseModel):
    """The API is up."""

    status: str
    service: str


class Health(Endpoint):
    """Report that the API is up."""

    method = "GET"
    path = "/health"
    response = HealthStatus

    # Async on purpose: it answers on the event loop, so probes still pass while every worker
    # thread waits on something slow (Navidrome thumbnails). A busy API is not a dead one.
    async def handle(self) -> dict[str, str]:
        return {"status": "ok", "service": "echora-backend"}
