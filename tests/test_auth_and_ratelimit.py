"""Unit tests for API key hashing, authentication, and token-bucket rate limiting."""

from unittest.mock import MagicMock

import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError, ProgrammingError
from structlog.testing import capture_logs

from app.api.suburbs import _get_suburb_repo
from app.domain.auth import (
    ApiKeyPrincipal,
    generate_api_key,
    hash_api_key,
    verify_api_key_hash,
)
from app.domain.errors import ServiceUnavailableError
from app.domain.ports import RateLimitDecision
from app.main import create_app
from app.repositories.api_key_repo import ApiKeyRepository
from app.repositories.orm import SuburbORM
from app.repositories.rate_limiter import (
    InMemoryTokenBucketRateLimiter,
    RedisTokenBucketRateLimiter,
)
from app.services.api_keys import create_api_key_record


class _FakeApiKeyStore:
    def __init__(self, principals: list[ApiKeyPrincipal]) -> None:
        self._by_hash = {p.key_hash: p for p in principals}

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        return self._by_hash.get(key_hash)


class _FakeSuburbRepo:
    def list_suburbs(
        self,
        *,
        region: str | None = None,
        max_commute_mins: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[SuburbORM], int]:
        return [], 0

    def get_by_slug_with_metrics(self, slug: str) -> SuburbORM | None:
        return None


class _FailingRateLimiter:
    def check(
        self,
        key: str,
        *,
        capacity: int,
        refill_per_sec: float,
    ) -> RateLimitDecision:
        raise ServiceUnavailableError("Rate limiter backend is temporarily unavailable.")


def _make_principal(
    *,
    key_id: int = 1,
    is_active: bool = True,
    capacity: int = 2,
    refill_per_sec: float = 0.5,
) -> tuple[str, ApiKeyPrincipal]:
    raw_key, key_prefix, key_hash = generate_api_key()
    return raw_key, ApiKeyPrincipal(
        id=key_id,
        name="test-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=capacity,
        rate_limit_refill_per_sec=refill_per_sec,
        is_active=is_active,
    )


def test_generate_hash_and_verify_api_key() -> None:
    raw_key, key_prefix, key_hash = generate_api_key()

    assert raw_key.startswith("ss_")
    assert key_prefix == raw_key[:12]
    assert len(key_hash) == 64
    assert key_hash == hash_api_key(raw_key)
    assert verify_api_key_hash(raw_key, key_hash)
    assert not verify_api_key_hash(raw_key + "x", key_hash)


def test_missing_unknown_and_inactive_keys_return_identical_401_problem() -> None:
    inactive_key, inactive_principal = _make_principal(key_id=1, is_active=False)
    app = create_app(
        api_key_store=_FakeApiKeyStore([inactive_principal]),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: _FakeSuburbRepo()
    client = TestClient(app)

    resp_missing = client.get("/v1/suburbs")
    resp_unknown = client.get("/v1/suburbs", headers={"X-API-Key": "ss_unknown_key"})
    resp_inactive = client.get("/v1/suburbs", headers={"X-API-Key": inactive_key})

    for resp in (resp_missing, resp_unknown, resp_inactive):
        assert resp.status_code == 401
        assert resp.headers["content-type"].startswith("application/problem+json")
        body = resp.json()
        assert body["status"] == 401
        assert body["title"] == "Unauthorized"
        assert resp.headers["WWW-Authenticate"] == "ApiKey"
        assert body["detail"] == "Invalid or missing API key."
        assert "request_id" in body


def test_token_bucket_burst_429_and_deterministic_refill() -> None:
    now = [100.0]
    raw_key, principal = _make_principal(key_id=7, capacity=2, refill_per_sec=0.5)
    limiter = InMemoryTokenBucketRateLimiter(clock=lambda: now[0])
    app = create_app(
        api_key_store=_FakeApiKeyStore([principal]),
        rate_limiter=limiter,
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: _FakeSuburbRepo()
    client = TestClient(app)
    headers = {"X-API-Key": raw_key}

    r1 = client.get("/v1/suburbs", headers=headers)
    assert r1.status_code == 200
    assert r1.headers["X-RateLimit-Limit"] == "2"
    assert r1.headers["X-RateLimit-Remaining"] == "1"

    r2 = client.get("/v1/suburbs", headers=headers)
    assert r2.status_code == 200
    assert r2.headers["X-RateLimit-Remaining"] == "0"

    r3 = client.get("/v1/suburbs", headers=headers)
    assert r3.status_code == 429
    assert r3.headers["content-type"].startswith("application/problem+json")
    assert r3.headers["Retry-After"] == "2"
    assert r3.headers["X-RateLimit-Limit"] == "2"
    assert r3.headers["X-RateLimit-Remaining"] == "0"
    assert r3.json()["title"] == "Rate Limit Exceeded"

    # Advance fake clock by 2.0 seconds -> 1 token refilled (0.5/s * 2s = 1.0).
    now[0] += 2.0
    r4 = client.get("/v1/suburbs", headers=headers)
    assert r4.status_code == 200
    assert r4.headers["X-RateLimit-Remaining"] == "0"


def test_rate_limiter_outage_fails_closed_with_503() -> None:
    raw_key, principal = _make_principal()
    app = create_app(
        api_key_store=_FakeApiKeyStore([principal]),
        rate_limiter=_FailingRateLimiter(),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: _FakeSuburbRepo()
    client = TestClient(app)

    resp = client.get("/v1/suburbs", headers={"X-API-Key": raw_key})

    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.json()["title"] == "Service Unavailable"


@pytest.mark.parametrize("error", [redis.ConnectionError("refused"), redis.TimeoutError("slow")])
def test_redis_errors_are_translated_to_503_and_cause_is_logged(error: redis.RedisError) -> None:
    raw_key, principal = _make_principal()
    client_mock = MagicMock()
    client_mock.register_script.return_value = MagicMock(side_effect=error)
    app = create_app(
        api_key_store=_FakeApiKeyStore([principal]),
        rate_limiter=RedisTokenBucketRateLimiter(client_mock),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: _FakeSuburbRepo()

    with capture_logs() as logs:
        resp = TestClient(app).get("/v1/suburbs", headers={"X-API-Key": raw_key})

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Rate limiter backend is temporarily unavailable."
    [entry] = [e for e in logs if e["event"] == "request_failed"]
    assert entry["error_type"] == type(error).__name__
    assert entry["error"] == str(error)
    assert entry["request_id"] == resp.headers["X-Request-ID"]


@pytest.mark.parametrize(
    ("error_class", "expected_status"),
    [(OperationalError, 503), (ProgrammingError, 500)],
)
def test_auth_store_errors_map_to_status_and_log_without_sql_parameters(
    monkeypatch: pytest.MonkeyPatch,
    error_class: type[OperationalError] | type[ProgrammingError],
    expected_status: int,
) -> None:
    def _raise(self: ApiKeyRepository, key_hash: str) -> None:
        raise error_class("SELECT 1", {"key_hash": "param-value"}, Exception("driver message"))

    monkeypatch.setattr(ApiKeyRepository, "get_by_hash", _raise)
    client = TestClient(create_app(), raise_server_exceptions=False)

    with capture_logs() as logs:
        resp = client.get("/v1/suburbs", headers={"X-API-Key": "ss_any"})

    assert resp.status_code == expected_status
    assert "driver message" not in resp.text
    if expected_status == 503:
        [entry] = [e for e in logs if e["event"] == "request_failed"]
        assert entry["error_type"] == "OperationalError"
        assert entry["error"] == "driver message"
        assert "param-value" not in str(entry)
    else:
        assert any(e["event"] == "unhandled_exception" for e in logs)


def test_create_api_key_rejects_overlong_name_before_touching_database() -> None:
    session = MagicMock()

    with pytest.raises(ValueError, match="at most 100"):
        create_api_key_record(session, name="x" * 101)

    session.commit.assert_not_called()
