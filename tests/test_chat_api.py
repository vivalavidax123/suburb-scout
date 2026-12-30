"""Unit tests for POST /v1/chat authentication, validation, rate limiting, and errors."""

from collections.abc import Sequence

from fastapi.testclient import TestClient

from app.domain.agent import LLMMessage, LLMResponse, TokenUsage, ToolSpec
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.domain.errors import ServiceUnavailableError
from app.main import create_app
from app.repositories.llm_bedrock import FakeLLMClient
from app.repositories.rate_limiter import InMemoryTokenBucketRateLimiter
from app.services.tools import ToolRegistry


class _SingleKeyStore:
    def __init__(self, principal: ApiKeyPrincipal) -> None:
        self._principal = principal

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        return self._principal if key_hash == self._principal.key_hash else None


class _FailingLLMClient:
    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise ServiceUnavailableError("LLM inference service is temporarily unavailable.")


def _make_principal(capacity: int = 5) -> tuple[str, ApiKeyPrincipal]:
    raw_key, key_prefix, key_hash = generate_api_key()
    return raw_key, ApiKeyPrincipal(
        id=1,
        name="chat-unit-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=capacity,
        rate_limit_refill_per_sec=0.5,
        is_active=True,
    )


def test_chat_requires_auth_and_validates_request_body() -> None:
    raw_key, principal = _make_principal()
    llm = FakeLLMClient([])
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=ToolRegistry(),
    )
    client = TestClient(app)

    r_unauth = client.post("/v1/chat", json={"message": "Hello"})
    assert r_unauth.status_code == 401
    assert r_unauth.headers["content-type"].startswith("application/problem+json")

    r_blank = client.post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "   "},
    )
    assert r_blank.status_code == 422
    assert r_blank.headers["content-type"].startswith("application/problem+json")


def test_chat_returns_answer_trace_usage_and_enforces_rate_limit() -> None:
    raw_key, principal = _make_principal(capacity=1)
    llm = FakeLLMClient(
        [
            LLMResponse(
                text="Try Carlton North for quiet inner-north living.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=110, output_tokens=20),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=95.0,
            )
        ]
    )
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=ToolRegistry(),
    )
    client = TestClient(app)
    headers = {"X-API-Key": raw_key}

    r1 = client.post(
        "/v1/chat",
        headers=headers,
        json={"message": "Quiet inner-north suburb?", "profile": "student"},
    )
    assert r1.status_code == 200
    assert r1.headers["X-RateLimit-Limit"] == "1"
    assert r1.headers["X-RateLimit-Remaining"] == "0"
    body = r1.json()
    assert "Carlton North" in body["answer"]
    assert body["usage"]["model_id"] == "amazon.nova-micro-v1:0"
    assert body["usage"]["steps"] == 1

    r2 = client.post("/v1/chat", headers=headers, json={"message": "Another query"})
    assert r2.status_code == 429
    assert int(r2.headers["Retry-After"]) >= 1


def test_chat_maps_llm_service_unavailable_to_rfc9457_503() -> None:
    raw_key, principal = _make_principal()
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=_FailingLLMClient(),
        tool_registry=ToolRegistry(),
    )
    client = TestClient(app)

    resp = client.post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "Recommend a suburb"},
    )
    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/problem+json")
    assert resp.json()["title"] == "Service Unavailable"
