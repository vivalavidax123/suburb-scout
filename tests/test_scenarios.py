"""Scripted FakeLLM HTTP contract scenarios and dependency/cache wiring boundary tests."""

from typing import Any

from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.requests import Request

from app.api.dependencies import (
    get_or_create_commute_provider,
    get_or_create_embedding_client,
    get_or_create_llm_client,
)
from app.config import Settings
from app.domain.agent import LLMResponse, TokenUsage, ToolCall
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.main import create_app
from app.repositories.cache import (
    CachingCommuteProvider,
    CachingEmbeddingClient,
    CachingLLMClient,
    InMemoryCacheStore,
)
from app.repositories.commute import PtvCommuteProvider
from app.repositories.embeddings import DeterministicHashEmbeddingClient
from app.repositories.llm_bedrock import BedrockConverseClient, FakeLLMClient
from app.repositories.rate_limiter import InMemoryTokenBucketRateLimiter
from app.services.tools import ToolDefinition, ToolRegistry


class _SingleKeyStore:
    def __init__(self, principal: ApiKeyPrincipal) -> None:
        self._principal = principal

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        return self._principal if key_hash == self._principal.key_hash else None


class _QueryArgs(BaseModel):
    query: str


class _SuburbArgs(BaseModel):
    suburb: str


class _CompareArgs(BaseModel):
    suburbs: list[str]


def _make_principal() -> tuple[str, ApiKeyPrincipal]:
    raw_key, key_prefix, key_hash = generate_api_key()
    return raw_key, ApiKeyPrincipal(
        id=42,
        name="scenario-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=10,
        rate_limit_refill_per_sec=1.0,
        is_active=True,
    )


def _carlton_north_payload() -> dict[str, Any]:
    return {
        "slug": "carlton-north",
        "name": "Carlton North",
        "postcode": "3054",
        "state": "VIC",
        "lga": "Yarra",
        "region": "Inner North",
        "population": 6500,
        "cbd_distance_km": 4.0,
        "cbd_commute_mins": 18,
        "transit_modes": ["tram", "bus"],
        "property_type": "1br_flat",
        "median_weekly_rent": 490,
        "rent_period": "2025-Q4",
        "rent_basis": "reported",
        "crime_rate_per_100k": 4200.0,
        "crime_year": 2025,
        "description": "Leafy village streets near university and cafes.",
        "score": {"overall": 82.5},
    }


def _parkville_payload() -> dict[str, Any]:
    return {
        "slug": "parkville",
        "name": "Parkville",
        "postcode": "3052",
        "state": "VIC",
        "lga": "Melbourne",
        "region": "Inner North",
        "population": 7400,
        "cbd_distance_km": 3.0,
        "cbd_commute_mins": 15,
        "transit_modes": ["tram", "train"],
        "property_type": "1br_flat",
        "median_weekly_rent": 485,
        "rent_period": "2025-Q4",
        "rent_basis": "reported",
        "crime_rate_per_100k": 3900.0,
        "crime_year": 2025,
        "description": "University and hospital precinct bordered by Royal Park.",
        "score": {"overall": 85.0},
    }


def test_chat_hybrid_rag_and_compare_scenario_filters_ungrounded_suburbs() -> None:
    """Multi-step /v1/chat returns grounded recommendations and drops ungrounded mentions."""
    raw_key, principal = _make_principal()
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="search_suburb_guides",
                description="Hybrid RAG guide search",
                args_model=_QueryArgs,
                handler=lambda _: {
                    "count": 2,
                    "mode": "hybrid",
                    "suburbs": [_carlton_north_payload(), _parkville_payload()],
                },
            ),
            ToolDefinition(
                name="compare_suburbs",
                description="Compare suburbs",
                args_model=_CompareArgs,
                handler=lambda _: {
                    "suburbs": [_parkville_payload(), _carlton_north_payload()],
                    "not_found": [],
                },
            ),
            ToolDefinition(
                name="score_suburb",
                description="Score suburb",
                args_model=_SuburbArgs,
                handler=lambda _: {"suburb": _parkville_payload()},
            ),
        ]
    )

    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        "c1",
                        "search_suburb_guides",
                        {"query": "quiet leafy streets near university"},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=200, output_tokens=30),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=80.0,
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        "c2",
                        "compare_suburbs",
                        {"suburbs": ["Parkville", "Carlton North"]},
                    ),
                ),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=350, output_tokens=40),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=95.0,
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall("c3", "score_suburb", {"suburb": "Parkville"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=400, output_tokens=35),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=90.0,
            ),
            # Deliberately mentions Toorak (3142), which was NEVER returned by any tool.
            LLMResponse(
                text=(
                    "Top picks: Parkville (3052) at $485/wk and Carlton North (3054) at $490/wk. "
                    "You might also have heard of Toorak (3142)."
                ),
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=450, output_tokens=55),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=110.0,
            ),
        ]
    )

    app = create_app(
        settings=Settings(_env_file=None, cache_enabled=False),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=registry,
    )

    resp = TestClient(app).post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "Quiet leafy suburbs near Melbourne Uni under $500/wk"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usage"]["steps"] == 4
    assert body["usage"]["stopped_reason"] == "end_turn"
    assert body["usage"]["total_input_tokens"] == 1400
    assert body["usage"]["total_output_tokens"] == 160
    # Exact equality also proves the ungrounded Toorak mention produced no card.
    fields = ("slug", "median_weekly_rent", "crime_rate_per_100k", "overall_score")
    assert [tuple(r[f] for f in fields) for r in body["recommendations"]] == [
        ("parkville", 485, 3900.0, 85.0),
        ("carlton-north", 490, 4200.0, 82.5),
    ]
    assert [
        [(tc["tool_name"], tc["status"]) for tc in step["tool_calls"]] for step in body["trace"]
    ] == [
        [("search_suburb_guides", "ok")],
        [("compare_suburbs", "ok")],
        [("score_suburb", "ok")],
        [],
    ]
    assert [(s["input_tokens"], s["output_tokens"]) for s in body["trace"]] == [
        (200, 30),
        (350, 40),
        (400, 35),
        (450, 55),
    ]


def test_chat_tool_error_self_correction_http_contract() -> None:
    """When step 1 hits a tool error, step 2 retries cleanly and trace records both statuses."""
    raw_key, principal = _make_principal()

    def _lookup(args: _SuburbArgs) -> dict[str, Any]:
        if args.suburb.lower() == "atlantis":
            return {"error": "Suburb not found: 'Atlantis'"}
        return {"suburb": _carlton_north_payload()}

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="get_suburb_profile",
                description="Lookup suburb",
                args_model=_SuburbArgs,
                handler=_lookup,
            )
        ]
    )

    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(ToolCall("e1", "get_suburb_profile", {"suburb": "Atlantis"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=150, output_tokens=20),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=50.0,
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall("e2", "get_suburb_profile", {"suburb": "Carlton North"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=220, output_tokens=25),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=60.0,
            ),
            LLMResponse(
                text="Carlton North (3054) has a median 1BR rent of $490/wk.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=300, output_tokens=35),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=70.0,
            ),
        ]
    )

    app = create_app(
        settings=Settings(_env_file=None, cache_enabled=False),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=registry,
    )

    resp = TestClient(app).post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "Tell me about Carlton North"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usage"]["steps"] == 3
    assert body["usage"]["stopped_reason"] == "end_turn"
    assert body["trace"][0]["tool_calls"][0]["status"] == "error"
    assert body["trace"][1]["tool_calls"][0]["status"] == "ok"
    assert [r["slug"] for r in body["recommendations"]] == ["carlton-north"]


def test_chat_max_steps_exhaustion_triggers_synthesis_http_contract() -> None:
    """Exceeding agent_max_steps triggers synthesis and reports max_steps_reached."""
    raw_key, principal = _make_principal()
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="get_suburb_profile",
                description="Lookup suburb",
                args_model=_SuburbArgs,
                handler=lambda _: {"suburb": _parkville_payload()},
            )
        ]
    )

    # agent_max_steps=2 -> 2 tool-calling turns + 1 forced synthesis turn = 3 responses.
    llm = FakeLLMClient(
        [
            LLMResponse(
                text="",
                tool_calls=(ToolCall("s1", "get_suburb_profile", {"suburb": "Parkville"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=100, output_tokens=15),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=40.0,
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall("s2", "get_suburb_profile", {"suburb": "Parkville"}),),
                stop_reason="tool_use",
                usage=TokenUsage(input_tokens=150, output_tokens=15),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=45.0,
            ),
            LLMResponse(
                text="Parkville (3052) is $485/wk with a 15-minute CBD commute.",
                tool_calls=(),
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=200, output_tokens=30),
                model_id="amazon.nova-micro-v1:0",
                latency_ms=55.0,
            ),
        ]
    )

    app = create_app(
        settings=Settings(
            _env_file=None,
            agent_max_steps=2,
            cache_enabled=False,
        ),
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
        llm_client=llm,
        tool_registry=registry,
    )

    resp = TestClient(app).post(
        "/v1/chat",
        headers={"X-API-Key": raw_key},
        json={"message": "Compare inner-north suburbs"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usage"]["stopped_reason"] == "max_steps_reached"
    assert body["usage"]["steps"] == 3
    assert [r["slug"] for r in body["recommendations"]] == ["parkville"]


def test_dependency_wiring_respects_cache_disabled_and_ptv_credentials() -> None:
    """Verify lazy dependency builders respect CACHE_ENABLED, PTV creds, and test injection."""
    # 1. CACHE_ENABLED=false leaves all lazily-created clients unwrapped.
    app_no_cache = create_app(
        settings=Settings(
            _env_file=None,
            cache_enabled=False,
            embedding_provider="local",
            aws_profile=None,
            ptv_dev_id="12345",
            ptv_api_key="secret",
        ),
    )
    req_no_cache = Request({"type": "http", "app": app_no_cache})
    assert isinstance(get_or_create_llm_client(req_no_cache), BedrockConverseClient)
    assert isinstance(
        get_or_create_embedding_client(req_no_cache),
        DeterministicHashEmbeddingClient,
    )
    assert isinstance(get_or_create_commute_provider(req_no_cache), PtvCommuteProvider)

    # 2. CACHE_ENABLED=true without PTV creds skips CachingCommuteProvider, but wraps embedding.
    app_no_ptv = create_app(
        settings=Settings(
            _env_file=None,
            cache_enabled=True,
            embedding_provider="local",
            aws_profile=None,
            ptv_dev_id=None,
            ptv_api_key=None,
        ),
        cache_store=InMemoryCacheStore(),
    )
    req_no_ptv = Request({"type": "http", "app": app_no_ptv})
    assert isinstance(get_or_create_commute_provider(req_no_ptv), PtvCommuteProvider)
    assert isinstance(get_or_create_embedding_client(req_no_ptv), CachingEmbeddingClient)

    # 3. CACHE_ENABLED=true WITH PTV creds wraps commute provider in CachingCommuteProvider.
    app_with_ptv = create_app(
        settings=Settings(
            _env_file=None,
            cache_enabled=True,
            embedding_provider="local",
            aws_profile=None,
            ptv_dev_id="12345",
            ptv_api_key="secret",
        ),
        cache_store=InMemoryCacheStore(),
    )
    req_with_ptv = Request({"type": "http", "app": app_with_ptv})
    assert isinstance(get_or_create_commute_provider(req_with_ptv), CachingCommuteProvider)

    # 4. Injected llm_client without explicit cache_store is NOT wrapped (preserves test isolation).
    injected_llm = FakeLLMClient([])
    app_injected = create_app(
        settings=Settings(_env_file=None, cache_enabled=True),
        llm_client=injected_llm,
    )
    req_injected = Request({"type": "http", "app": app_injected})
    resolved_llm = get_or_create_llm_client(req_injected)
    assert resolved_llm is injected_llm
    assert not isinstance(resolved_llm, CachingLLMClient)
