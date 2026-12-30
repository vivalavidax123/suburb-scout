"""Unit tests for Phase 4 three-tier caching decorators, metrics, and Fail-Open Redis store."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import redis

from app.domain.agent import (
    CommuteEstimate,
    LLMMessage,
    LLMResponse,
    SuburbSearchRow,
    TokenUsage,
    ToolCall,
)
from app.repositories.cache import (
    CacheMetrics,
    CachingCommuteProvider,
    CachingEmbeddingClient,
    CachingLLMClient,
    InMemoryCacheStore,
    RedisCacheStore,
)
from app.repositories.embeddings import DeterministicHashEmbeddingClient


def _sample_suburb() -> SuburbSearchRow:
    return SuburbSearchRow(
        slug="carlton-north",
        name="Carlton North",
        postcode="3054",
        state="VIC",
        lga="Yarra",
        region="Inner North",
        latitude=-37.785,
        longitude=144.97,
        population=6500,
        cbd_distance_km=4.0,
        cbd_commute_mins=18,
        transit_modes=("tram", "bus"),
        property_type="1br_flat",
        median_weekly_rent=490,
        rent_period="2025-Q4",
        rent_basis="reported",
        crime_rate_per_100k=4200.0,
        crime_year=2025,
        description="Leafy village streets.",
    )


def test_in_memory_cache_store_ttl_expiration() -> None:
    now = [100.0]
    store = InMemoryCacheStore(clock=lambda: now[0])
    store.set("k1", "v1", ttl_secs=10)
    assert store.get("k1") == "v1"

    now[0] = 109.9
    assert store.get("k1") == "v1"

    now[0] = 110.0
    assert store.get("k1") is None

    # Non-positive TTL is ignored.
    store.set("k2", "v2", ttl_secs=0)
    assert store.get("k2") is None


def test_redis_cache_store_is_fail_open_on_redis_error() -> None:
    mock_redis = MagicMock()
    mock_redis.get.side_effect = redis.ConnectionError("connection refused")
    mock_redis.set.side_effect = redis.TimeoutError("timed out")

    store = RedisCacheStore(mock_redis)
    assert store.get("emb:local-hash-v1:abc") is None
    # Must not raise on write failure.
    store.set("emb:local-hash-v1:abc", "[0.1]", ttl_secs=60)


def test_cache_metrics_tracks_hits_misses_and_hit_rate() -> None:
    metrics = CacheMetrics()
    assert metrics.snapshot()["llm"].hit_rate == 0.0

    metrics.record("llm", hit=False)
    metrics.record("llm", hit=True)
    metrics.record("llm", hit=True)
    llm_stats = metrics.snapshot()["llm"]
    assert llm_stats.hits == 2
    assert llm_stats.misses == 1
    assert llm_stats.hit_rate == round(2 / 3, 4)


def test_caching_embedding_client_deduplicates_calls() -> None:
    real = DeterministicHashEmbeddingClient()
    inner = MagicMock(wraps=real)
    inner.model_id = real.model_id
    inner.dimensions = real.dimensions
    store = InMemoryCacheStore()
    metrics = CacheMetrics()
    cached = CachingEmbeddingClient(inner, store, ttl_secs=300, metrics=metrics)

    v1 = cached.embed("quiet leafy cafes")
    v2 = cached.embed("  quiet   leafy cafes ")
    assert v1 == v2
    assert inner.embed.call_count == 1

    stats = metrics.snapshot()["embedding"]
    assert stats.misses == 1
    assert stats.hits == 1


def test_caching_llm_client_zero_tokens_on_hit_exact_key_and_skips_max_tokens() -> None:
    inner = MagicMock()
    inner.converse.return_value = LLMResponse(
        text="Top pick: Carlton North",
        tool_calls=(ToolCall("id-1", "search_suburbs", {"max_weekly_rent": 500}),),
        stop_reason="tool_use",
        usage=TokenUsage(input_tokens=320, output_tokens=55),
        model_id="amazon.nova-micro-v1:0",
        latency_ms=420.0,
    )

    store = InMemoryCacheStore()
    metrics = CacheMetrics()
    cached = CachingLLMClient(
        inner,
        store,
        model_id="amazon.nova-micro-v1:0",
        ttl_secs=3600,
        metrics=metrics,
    )

    msg_500 = (LLMMessage(role="user", text="Suburbs under $500/wk"),)
    r1 = cached.converse(messages=msg_500, system_prompt="sys")
    assert r1.usage == TokenUsage(input_tokens=320, output_tokens=55)
    assert inner.converse.call_count == 1

    # Identical call hits cache -> zero tokens reported and actual lookup latency (< inner 420ms).
    r2 = cached.converse(messages=msg_500, system_prompt="sys")
    assert inner.converse.call_count == 1
    assert r2.text == r1.text
    assert r2.tool_calls == r1.tool_calls
    assert r2.usage == TokenUsage(input_tokens=0, output_tokens=0)
    assert 0.0 <= r2.latency_ms < 420.0

    # Different budget ($550) MUST miss cache (exact match, no semantic fuzzing).
    msg_550 = (LLMMessage(role="user", text="Suburbs under $550/wk"),)
    cached.converse(messages=msg_550, system_prompt="sys")
    assert inner.converse.call_count == 2

    # Truncated max_tokens response MUST NOT be cached.
    inner.converse.return_value = LLMResponse(
        text="Truncated...",
        tool_calls=(),
        stop_reason="max_tokens",
        usage=TokenUsage(input_tokens=200, output_tokens=1024),
        model_id="amazon.nova-micro-v1:0",
        latency_ms=500.0,
    )
    msg_trunc = (LLMMessage(role="user", text="Tell me everything"),)
    cached.converse(messages=msg_trunc, system_prompt="sys")
    cached.converse(messages=msg_trunc, system_prompt="sys")
    assert inner.converse.call_count == 4

    stats = metrics.snapshot()["llm"]
    assert stats.hits == 1
    assert stats.misses == 4


def test_caching_commute_provider_buckets_ptv_and_skips_baseline_fallback() -> None:
    clock = [datetime(2026, 6, 1, 10, 5, 0, tzinfo=UTC)]
    store = InMemoryCacheStore()
    metrics = CacheMetrics()
    suburb = _sample_suburb()

    inner = MagicMock()
    inner.get_cbd_commute.return_value = CommuteEstimate(
        suburb_name="Carlton North",
        cbd_commute_mins=18,
        transit_modes=("tram", "bus"),
        source="ptv_v3+baseline",
        note="Live PTV stop verified.",
    )

    cached = CachingCommuteProvider(
        inner,
        store,
        ttl_secs=900,
        bucket_mins=15,
        metrics=metrics,
        now_fn=lambda: clock[0],
    )

    # First call misses and caches.
    est1 = cached.get_cbd_commute(suburb)
    assert est1.source == "ptv_v3+baseline"
    assert inner.get_cbd_commute.call_count == 1

    # Same 15-minute bucket (10:12) hits cache.
    clock[0] = datetime(2026, 6, 1, 10, 12, 0, tzinfo=UTC)
    est2 = cached.get_cbd_commute(suburb)
    assert est2 == est1
    assert inner.get_cbd_commute.call_count == 1

    # Next 15-minute bucket (10:16) misses cache.
    clock[0] = datetime(2026, 6, 1, 10, 16, 0, tzinfo=UTC)
    cached.get_cbd_commute(suburb)
    assert inner.get_cbd_commute.call_count == 2

    # Fallback baseline_db responses MUST NOT be cached.
    inner.get_cbd_commute.return_value = CommuteEstimate(
        suburb_name="Carlton North",
        cbd_commute_mins=18,
        transit_modes=("tram", "bus"),
        source="baseline_db",
        note="Baseline estimate.",
    )
    clock[0] = datetime(2026, 6, 1, 10, 31, 0, tzinfo=UTC)
    cached.get_cbd_commute(suburb)
    cached.get_cbd_commute(suburb)
    assert inner.get_cbd_commute.call_count == 4
