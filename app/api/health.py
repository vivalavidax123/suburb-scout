"""Health (liveness) and readiness endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app import __version__
from app.api.dependencies import get_readiness_checker
from app.config import Settings, get_settings
from app.domain.errors import ServiceUnavailableError
from app.domain.ports import ReadinessChecker

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Response payload for the liveness endpoint."""

    status: Literal["ok"]
    service: str
    environment: str
    version: str


class ReadinessResponse(BaseModel):
    """Response payload for the readiness endpoint."""

    status: Literal["ready"]
    checks: dict[str, str]


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return process liveness metadata without probing external dependencies."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.app_env,
        version=__version__,
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness_check(
    checker: Annotated[ReadinessChecker, Depends(get_readiness_checker)],
) -> ReadinessResponse:
    """Probe PostgreSQL and Redis readiness; fail with RFC 9457 503 if any check fails."""
    checks = checker.check()
    if any(state != "ok" for state in checks.values()):
        raise ServiceUnavailableError(
            "One or more backing services are unavailable.",
            extra={"checks": checks},
        )
    return ReadinessResponse(status="ready", checks=checks)
