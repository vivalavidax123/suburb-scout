"""Unit tests for X-Request-ID middleware, GET /ready, and RFC 9457 error handling."""

from unittest.mock import MagicMock

import redis
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs

from app.api.suburbs import _get_suburb_repo
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.main import create_app
from app.repositories.rate_limiter import InMemoryTokenBucketRateLimiter


class _StaticReadinessChecker:
    def __init__(self, checks: dict[str, str]) -> None:
        self._checks = checks

    def check(self) -> dict[str, str]:
        return dict(self._checks)


class _SingleKeyStore:
    def __init__(self, principal: ApiKeyPrincipal) -> None:
        self._principal = principal

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        return self._principal if key_hash == self._principal.key_hash else None


def test_request_id_generated_echoed_and_sanitized() -> None:
    client = TestClient(create_app())

    r_generated = client.get("/health")
    assert r_generated.status_code == 200
    assert len(r_generated.headers["X-Request-ID"]) == 32

    r_echoed = client.get("/health", headers={"X-Request-ID": "req-abc_123.ok"})
    assert r_echoed.headers["X-Request-ID"] == "req-abc_123.ok"

    r_invalid = client.get("/health", headers={"X-Request-ID": "bad id with spaces!"})
    assert r_invalid.headers["X-Request-ID"] != "bad id with spaces!"
    assert len(r_invalid.headers["X-Request-ID"]) == 32


def test_readiness_returns_200_when_all_dependencies_healthy() -> None:
    app = create_app(readiness_checker=_StaticReadinessChecker({"postgres": "ok", "redis": "ok"}))
    client = TestClient(app)

    resp = client.get("/ready")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "checks": {"postgres": "ok", "redis": "ok"}}


def test_readiness_returns_503_problem_when_dependency_fails() -> None:
    app = create_app(
        readiness_checker=_StaticReadinessChecker({"postgres": "ok", "redis": "error"})
    )
    client = TestClient(app)

    resp = client.get("/ready")

    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/problem+json")
    body = resp.json()
    assert body["status"] == 503
    assert body["checks"] == {"postgres": "ok", "redis": "error"}
    assert body["request_id"] == resp.headers["X-Request-ID"]


def test_unknown_route_and_validation_error_use_rfc9457() -> None:
    raw_key, key_prefix, key_hash = generate_api_key()
    principal = ApiKeyPrincipal(
        id=1,
        name="test",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=10,
        rate_limit_refill_per_sec=1.0,
        is_active=True,
    )
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: object()
    client = TestClient(app)

    r_404 = client.get("/does-not-exist")
    assert r_404.status_code == 404
    assert r_404.headers["content-type"].startswith("application/problem+json")
    assert r_404.json()["instance"] == "/does-not-exist"
    assert r_404.json()["request_id"] == r_404.headers["X-Request-ID"]

    r_422 = client.get("/v1/suburbs?limit=9999", headers={"X-API-Key": raw_key})
    assert r_422.status_code == 422
    assert r_422.headers["content-type"].startswith("application/problem+json")
    body = r_422.json()
    assert body["title"] == "Validation Error"
    assert isinstance(body["errors"], list) and len(body["errors"]) >= 1


def test_unhandled_exception_returns_sanitized_500_with_request_id() -> None:
    app = create_app()

    @app.get("/boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("secret-internal-detail")

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/boom", headers={"X-Request-ID": "trace-500-test"})

    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.headers["X-Request-ID"] == "trace-500-test"
    body = resp.json()
    assert body["status"] == 500
    assert body["request_id"] == "trace-500-test"
    assert "secret-internal-detail" not in resp.text


def test_real_readiness_checker_reports_and_logs_both_dependency_failures() -> None:
    engine = MagicMock()
    engine.connect.side_effect = OperationalError("SELECT 1", {}, Exception("down"))
    redis_client = MagicMock()
    redis_client.ping.side_effect = redis.ConnectionError("down")
    app = create_app(engine=engine, redis_client=redis_client)

    with capture_logs() as logs:
        resp = TestClient(app).get("/ready")

    assert resp.status_code == 503
    assert resp.json()["checks"] == {"postgres": "error", "redis": "error"}
    failures = {
        e["dependency"]: e["error_type"] for e in logs if e["event"] == "readiness_check_failed"
    }
    assert failures == {"postgres": "OperationalError", "redis": "ConnectionError"}
