"""Unit tests for Phase 6 LLM cost estimation, CloudWatch EMF telemetry, and dashboard."""

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.config import Settings
from app.domain.agent import LLMMessage, LLMResponse, TokenUsage, ToolCall, ToolSpec
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.domain.errors import ServiceUnavailableError
from app.domain.observability import MetricDatum, MetricUnit, estimate_llm_cost
from app.main import create_app
from app.repositories.cache import CacheMetrics, CachingLLMClient, InMemoryCacheStore
from app.repositories.llm_bedrock import FakeLLMClient
from app.repositories.metrics_emf import (
    CloudWatchEmfEmitter,
    InMemoryMetricsEmitter,
    NoopMetricsEmitter,
)
from app.repositories.rate_limiter import InMemoryTokenBucketRateLimiter
from app.services.tools import ToolDefinition, ToolRegistry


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
        raise ServiceUnavailableError("Bedrock unavailable")


class _RaisingMetricsEmitter:
    def emit(
        self,
        *,
        operation: str,
        metrics: Sequence[MetricDatum],
        properties: Mapping[str, Any] | None = None,
    ) -> None:
        raise ValueError("Simulated telemetry failure")


class _BrokenStream(io.StringIO):
    def write(self, s: str) -> int:
        raise OSError("broken pipe")


class _SuburbArgs(BaseModel):
    suburb: str


class _AlwaysOkReadiness:
    def check(self) -> dict[str, str]:
        return {"postgres": "ok", "redis": "ok"}


def _make_principal() -> tuple[str, ApiKeyPrincipal]:
    raw_key, key_prefix, key_hash = generate_api_key()
    return raw_key, ApiKeyPrincipal(
        id=99,
        name="obs-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=20,
        rate_limit_refill_per_sec=2.0,
        is_active=True,
    )


def test_estimate_llm_cost_sydney_pricing_prefix_cache_hit_and_unknown() -> None:
    # Nova Micro Sydney: $0.037 / 1M input, $0.148 / 1M output.
    micro = estimate_llm_cost("amazon.nova-micro-v1:0", 1_000_000, 1_000_000)
    assert micro.pricing_known is True
    assert micro.cost_usd == pytest.approx(0.185)

    # Cross-region prefix resolves to base model pricing.
    haiku = estimate_llm_cost("au.anthropic.claude-3-5-haiku-20241022-v1:0", 500_000, 100_000)
    assert haiku.pricing_known is True
    assert haiku.cost_usd == pytest.approx(1.0)

    # Cache hit (0 tokens) reports $0.0 with known pricing.
    cached = estimate_llm_cost("amazon.nova-micro-v1:0", 0, 0)
    assert cached.pricing_known is True
    assert cached.cost_usd == 0.0

    # Unknown model degrades gracefully without raising.
    unknown = estimate_llm_cost("vendor.future-model-v9", 10_000, 5_000)
    assert unknown.pricing_known is False
    assert unknown.cost_usd == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        estimate_llm_cost("amazon.nova-micro-v1:0", -1, 0)


def test_cloudwatch_emf_emitter_schema_validation_and_fail_safety() -> None:
    with pytest.raises(ValueError, match="AWS/"):
        CloudWatchEmfEmitter(namespace="AWS/Custom")

    with pytest.raises(ValueError, match="1..1024"):
        CloudWatchEmfEmitter(service_name="   ")

    buf = io.StringIO()
    emitter = CloudWatchEmfEmitter(
        namespace="SuburbScout",
        service_name="suburb-scout",
        environment="prod",
        stream=buf,
        clock_ms=lambda: 1735550000123,
    )

    emitter.emit(
        operation="chat_agent",
        metrics=(
            MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),
            MetricDatum("ChatLatencyMs", 142.5, MetricUnit.MILLISECONDS),
            MetricDatum("EstimatedCostUsd", 0.00012, MetricUnit.NONE),
        ),
        properties={
            "request_id": "req-abc-123",
            "ServiceName": "attempt-overwrite",
            "_aws": "attempt-overwrite",
            "ChatRequestCount": 999,
        },
    )

    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 1
    doc = json.loads(lines[0])

    # EMF _aws header checks
    assert doc["_aws"]["Timestamp"] == 1735550000123
    directives = doc["_aws"]["CloudWatchMetrics"]
    assert len(directives) == 1
    directive = directives[0]
    assert directive["Namespace"] == "SuburbScout"
    assert directive["Dimensions"] == [["ServiceName", "Environment", "Operation"]]
    assert directive["Metrics"] == [
        {"Name": "ChatRequestCount", "Unit": "Count"},
        {"Name": "ChatLatencyMs", "Unit": "Milliseconds"},
        {"Name": "EstimatedCostUsd", "Unit": "None"},
    ]

    # Root dimensions & metric values cannot be overwritten by properties
    assert doc["ServiceName"] == "suburb-scout"
    assert doc["Environment"] == "prod"
    assert doc["Operation"] == "chat_agent"
    assert doc["ChatRequestCount"] == 1
    assert doc["ChatLatencyMs"] == 142.5
    assert doc["EstimatedCostUsd"] == pytest.approx(0.00012)
    assert doc["request_id"] == "req-abc-123"

    # Empty metrics produce no output.
    buf.truncate(0)
    buf.seek(0)
    emitter.emit(operation="chat_agent", metrics=())
    assert buf.getvalue() == ""

    # Non-serializable property, blank operation, and broken stream NEVER raise.
    emitter.emit(
        operation="chat_agent",
        metrics=(MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),),
        properties={"bad": object()},
    )
    emitter.emit(
        operation="   ",
        metrics=(MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),),
    )
    broken_emitter = CloudWatchEmfEmitter(stream=_BrokenStream())
    broken_emitter.emit(
        operation="http_request",
        metrics=(MetricDatum("HttpRequestCount", 1, MetricUnit.COUNT),),
    )

    # NoopMetricsEmitter accepts calls cleanly.
    NoopMetricsEmitter().emit(
        operation="http_request",
        metrics=(MetricDatum("HttpRequestCount", 1, MetricUnit.COUNT),),
    )


def test_cache_hit_survives_metric_emission_failure() -> None:
    """A telemetry error inside CacheMetrics.record() must NEVER turn a cache hit into a miss."""
    inner = FakeLLMClient(
        [
            LLMResponse(
                text="Carlton North (3054)",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=200, output_tokens=40),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=50.0,
            )
        ]
    )
    cache_metrics = CacheMetrics(emitter=_RaisingMetricsEmitter())
    cached_llm = CachingLLMClient(
        inner,
        InMemoryCacheStore(),
        model_id="amazon.nova-micro-v1:0",
        metrics=cache_metrics,
    )

    messages = (LLMMessage(role="user", text="Quiet inner north?"),)
    r1 = cached_llm.converse(messages=messages, system_prompt="sys")
    assert r1.usage == TokenUsage(input_tokens=200, output_tokens=40)

    # Second call MUST hit cache even though emitter raises ValueError.
    # If it fell through to inner FakeLLMClient, FakeLLMClient would raise RuntimeError!
    r2 = cached_llm.converse(messages=messages, system_prompt="sys")
    assert r2.text == "Carlton North (3054)"
    assert r2.usage == TokenUsage(input_tokens=0, output_tokens=0)


def test_http_middleware_emits_emf_skips_probes_and_tracks_chat_errors() -> None:
    raw_key, principal = _make_principal()
    emitter = InMemoryMetricsEmitter()
    app = create_app(
        settings=Settings(_env_file=None, metrics_emf_enabled=True),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        readiness_checker=_AlwaysOkReadiness(),
        llm_client=_FailingLLMClient(),
        tool_registry=ToolRegistry(),
        metrics_emitter=emitter,
    )
    client = TestClient(app)

    # Probe endpoints must NOT emit http_request EMF events.
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200
    assert emitter.events == []

    # 401 unauthorized emits http_request with Http4xxCount=1.
    r_unauth = client.post("/v1/chat", json={"message": "Hello"})
    assert r_unauth.status_code == 401
    assert len(emitter.events) == 1
    ev_401 = emitter.events[0]
    assert ev_401.operation == "http_request"
    assert ev_401.metrics["HttpRequestCount"] == (1, MetricUnit.COUNT)
    assert ev_401.metrics["Http4xxCount"] == (1, MetricUnit.COUNT)
    assert ev_401.metrics["Http5xxCount"] == (0, MetricUnit.COUNT)
    assert ev_401.properties["request_id"] == r_unauth.headers["X-Request-ID"]

    # 503 LLM outage emits BOTH chat_agent (ChatErrorCount=1) AND http_request (Http5xxCount=1).
    emitter.clear()
    r_503 = client.post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "Recommend a suburb"},
    )
    assert r_503.status_code == 503
    chat_events = [e for e in emitter.events if e.operation == "chat_agent"]
    http_events = [e for e in emitter.events if e.operation == "http_request"]
    assert len(chat_events) == 1
    assert chat_events[0].metrics["ChatRequestCount"] == (1, MetricUnit.COUNT)
    assert chat_events[0].metrics["ChatErrorCount"] == (1, MetricUnit.COUNT)
    assert chat_events[0].properties["error_type"] == "ServiceUnavailableError"
    assert len(http_events) == 1
    assert http_events[0].metrics["Http5xxCount"] == (1, MetricUnit.COUNT)


def test_chat_cost_sum_matches_trace_cache_hit_is_zero_and_unknown_model_flagged() -> None:
    raw_key, principal = _make_principal()
    emitter = InMemoryMetricsEmitter()
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="get_suburb_profile",
                description="Lookup suburb",
                args_model=_SuburbArgs,
                handler=lambda _: {"error": "Suburb not found"},
            )
        ]
    )

    # agent_max_steps=1 -> 1 tool-calling turn + 1 synthesis turn = 2 steps.
    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(ToolCall("t1", "get_suburb_profile", {"suburb": "Unknown"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=1_000, output_tokens=200),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=40.0,
            ),
            LLMResponse(
                text="Could not find that suburb.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=1_500, output_tokens=300),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=50.0,
            ),
        ]
    )
    app = create_app(
        settings=Settings(
            _env_file=None,
            agent_max_steps=1,
            cache_enabled=True,
            metrics_emf_enabled=True,
        ),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=registry,
        cache_store=InMemoryCacheStore(),
        metrics_emitter=emitter,
    )
    client = TestClient(app)
    headers = {"X-API-Key": raw_key}
    payload = {"message": "Find Unknown suburb"}

    r1 = client.post("/v1/chat", headers=headers, json=payload)
    assert r1.status_code == 200
    b1 = r1.json()
    trace_cost_sum = round(sum(step["estimated_cost_usd"] for step in b1["trace"]), 8)
    assert b1["usage"]["estimated_cost_usd"] == trace_cost_sum
    assert b1["usage"]["estimated_cost_usd"] > 0.0

    chat_ev1 = [e for e in emitter.events if e.operation == "chat_agent"][-1]
    assert chat_ev1.metrics["ChatErrorCount"] == (0, MetricUnit.COUNT)
    assert chat_ev1.metrics["ToolCallCount"] == (1, MetricUnit.COUNT)
    assert chat_ev1.metrics["ToolErrorCount"] == (1, MetricUnit.COUNT)
    assert chat_ev1.metrics["EstimatedCostUsd"] == (trace_cost_sum, MetricUnit.NONE)
    assert chat_ev1.properties["pricing_known"] is True

    # Second identical request hits Tier-2 LLM cache -> $0.0 cost + cache_llm hit EMF.
    emitter.clear()
    r2 = client.post("/v1/chat", headers=headers, json=payload)
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["usage"]["estimated_cost_usd"] == 0.0
    cache_hits = [
        e
        for e in emitter.events
        if e.operation == "cache_llm" and e.metrics["CacheHitCount"][0] == 1
    ]
    assert len(cache_hits) == 2

    # Unknown model emits pricing_known=False so it is distinguishable from a $0 cache hit.
    unknown_emitter = InMemoryMetricsEmitter()
    app_unknown = create_app(
        settings=Settings(_env_file=None, cache_enabled=False, metrics_emf_enabled=True),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=FakeLLMClient(
            [
                LLMResponse(
                    text="Done.",
                    tool_calls=(),
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=500, output_tokens=100),
                    model_id="vendor.unlisted-model-v1",
                    latency_ms=30.0,
                )
            ]
        ),
        tool_registry=ToolRegistry(),
        metrics_emitter=unknown_emitter,
    )
    r_unk = TestClient(app_unknown).post("/v1/chat", headers=headers, json={"message": "Hi"})
    assert r_unk.status_code == 200
    assert r_unk.json()["usage"]["estimated_cost_usd"] == 0.0
    chat_unk = [e for e in unknown_emitter.events if e.operation == "chat_agent"][0]
    assert chat_unk.properties["pricing_known"] is False


def test_cloudwatch_dashboard_json_matches_emitted_emf_tuples() -> None:
    """Cross-validate every dashboard (namespace, metric, dimensions) against real EMF output."""
    dashboard_path = Path("infra/cloudwatch/dashboard.json")
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))

    assert dashboard["start"] == "-PT8H"
    assert dashboard["periodOverride"] == "inherit"
    assert len(dashboard["widgets"]) >= 6

    # Capture real CloudWatchEmfEmitter lines for all 5 emitted operations in prod config.
    buf = io.StringIO()
    emf = CloudWatchEmfEmitter(
        namespace="SuburbScout",
        service_name="suburb-scout",
        environment="prod",
        stream=buf,
        clock_ms=lambda: 1735550000000,
    )
    emf.emit(
        operation="http_request",
        metrics=(
            MetricDatum("HttpRequestCount", 1, MetricUnit.COUNT),
            MetricDatum("HttpLatencyMs", 12.0, MetricUnit.MILLISECONDS),
            MetricDatum("Http4xxCount", 0, MetricUnit.COUNT),
            MetricDatum("Http5xxCount", 0, MetricUnit.COUNT),
        ),
    )
    emf.emit(
        operation="chat_agent",
        metrics=(
            MetricDatum("ChatRequestCount", 1, MetricUnit.COUNT),
            MetricDatum("ChatErrorCount", 0, MetricUnit.COUNT),
            MetricDatum("ChatLatencyMs", 120.0, MetricUnit.MILLISECONDS),
            MetricDatum("AgentSteps", 2, MetricUnit.COUNT),
            MetricDatum("LlmInputTokens", 500, MetricUnit.COUNT),
            MetricDatum("LlmOutputTokens", 80, MetricUnit.COUNT),
            MetricDatum("EstimatedCostUsd", 0.00003, MetricUnit.NONE),
            MetricDatum("ToolCallCount", 1, MetricUnit.COUNT),
            MetricDatum("ToolErrorCount", 0, MetricUnit.COUNT),
        ),
    )
    for tier in ("embedding", "llm", "commute"):
        emf.emit(
            operation=f"cache_{tier}",
            metrics=(
                MetricDatum("CacheHitCount", 1, MetricUnit.COUNT),
                MetricDatum("CacheMissCount", 0, MetricUnit.COUNT),
            ),
        )

    emitted_tuples: set[tuple[str, str, tuple[tuple[str, str], ...]]] = set()
    for line in buf.getvalue().strip().splitlines():
        doc = json.loads(line)
        directive = doc["_aws"]["CloudWatchMetrics"][0]
        namespace = directive["Namespace"]
        dim_names = directive["Dimensions"][0]
        dims = tuple((name, doc[name]) for name in dim_names)
        for metric_def in directive["Metrics"]:
            emitted_tuples.add((namespace, metric_def["Name"], dims))

    dashboard_tuples: set[tuple[str, str, tuple[tuple[str, str], ...]]] = set()
    for widget in dashboard["widgets"]:
        assert widget["x"] >= 0
        assert widget["width"] > 0
        assert widget["x"] + widget["width"] <= 24
        if widget["type"] != "metric":
            continue
        for entry in widget["properties"]["metrics"]:
            parts = [p for p in entry if isinstance(p, str)]
            ns, metric_name = parts[0], parts[1]
            dim_pairs = tuple((parts[i], parts[i + 1]) for i in range(2, len(parts), 2))
            dashboard_tuples.add((ns, metric_name, dim_pairs))

    assert dashboard_tuples
    assert dashboard_tuples.issubset(emitted_tuples)
