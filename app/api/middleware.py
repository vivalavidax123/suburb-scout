"""Pure ASGI middleware for X-Request-ID propagation and structured request logging."""

import re
import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.domain.observability import MetricDatum, MetricsEmitter, MetricUnit

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_REQUEST_ID_HEADER = b"x-request-id"
_PROBE_PATHS = frozenset({"/health", "/ready"})

logger = structlog.get_logger("app.http")


def _extract_or_generate_request_id(scope: Scope) -> str:
    """Return a validated incoming X-Request-ID header or a fresh UUID4 hex string."""
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for raw_name, raw_value in headers:
        if raw_name.lower() == _REQUEST_ID_HEADER:
            candidate = raw_value.decode("latin-1").strip()
            if _SAFE_REQUEST_ID_RE.match(candidate):
                return candidate
            break
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Bind request_id to ASGI state and structlog contextvars on every HTTP request."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        metrics_emitter: MetricsEmitter | None = None,
    ) -> None:
        self.app = app
        self._metrics_emitter = metrics_emitter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _extract_or_generate_request_id(scope)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))
        start = time.perf_counter()
        status_code = 500

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=method,
            path=path,
        )

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                existing = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != _REQUEST_ID_HEADER
                ]
                existing.append((_REQUEST_ID_HEADER, request_id.encode("ascii")))
                message["headers"] = existing
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            try:
                duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
                logger.info(
                    "request_completed",
                    status_code=status_code,
                    duration_ms=duration_ms,
                )
                if self._metrics_emitter is not None and path not in _PROBE_PATHS:
                    self._metrics_emitter.emit(
                        operation="http_request",
                        metrics=(
                            MetricDatum("HttpRequestCount", 1, MetricUnit.COUNT),
                            MetricDatum("HttpLatencyMs", duration_ms, MetricUnit.MILLISECONDS),
                            MetricDatum(
                                "Http4xxCount",
                                1 if 400 <= status_code < 500 else 0,
                                MetricUnit.COUNT,
                            ),
                            MetricDatum(
                                "Http5xxCount",
                                1 if status_code >= 500 else 0,
                                MetricUnit.COUNT,
                            ),
                        ),
                        properties={
                            "request_id": request_id,
                            "method": method,
                            "path": path,
                            "status_code": status_code,
                        },
                    )
            finally:
                structlog.contextvars.clear_contextvars()
