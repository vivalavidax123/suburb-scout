"""Fail-Open Redis cache store, metrics, and 3-tier Decorator wrappers."""

import json
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

import redis
import structlog

from app.domain.agent import (
    CommuteEstimate,
    CommuteProvider,
    LLMClient,
    LLMMessage,
    LLMResponse,
    SuburbSearchRow,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from app.domain.cache import (
    CacheStore,
    CacheTierStats,
    commute_cache_key,
    embedding_cache_key,
    llm_cache_key,
)
from app.domain.observability import MetricDatum, MetricsEmitter, MetricUnit
from app.domain.rag import EmbeddingClient

logger = structlog.get_logger("app.cache")

_CACHEABLE_STOP_REASONS = frozenset({"end_turn", "tool_use"})


class CacheMetrics:
    """Thread-safe hit/miss counters across embedding, llm, and commute cache tiers."""

    def __init__(self, emitter: MetricsEmitter | None = None) -> None:
        self._lock = threading.Lock()
        self._emitter = emitter
        self._counts: dict[str, list[int]] = {
            "embedding": [0, 0],
            "llm": [0, 0],
            "commute": [0, 0],
        }

    def record(self, tier: str, *, hit: bool, **extra: Any) -> None:
        with self._lock:
            bucket = self._counts.setdefault(tier, [0, 0])
            if hit:
                bucket[0] += 1
            else:
                bucket[1] += 1
        logger.info("cache_lookup", tier=tier, hit=hit, **extra)
        if self._emitter is not None:
            try:
                self._emitter.emit(
                    operation=f"cache_{tier}",
                    metrics=(
                        MetricDatum("CacheHitCount", 1 if hit else 0, MetricUnit.COUNT),
                        MetricDatum("CacheMissCount", 0 if hit else 1, MetricUnit.COUNT),
                    ),
                    properties={"tier": tier, **extra},
                )
            except Exception:
                logger.warning("cache_metric_emit_failed", tier=tier)

    def snapshot(self) -> dict[str, CacheTierStats]:
        with self._lock:
            return {
                tier: CacheTierStats(hits=counts[0], misses=counts[1])
                for tier, counts in self._counts.items()
            }


class RedisCacheStore:
    """Fail-Open Redis string cache store (logs warnings and degrades gracefully on errors)."""

    def __init__(self, redis_client: redis.Redis) -> None:
        self._redis = redis_client

    def get(self, key: str) -> str | None:
        try:
            value = self._redis.get(key)
        except redis.RedisError as exc:
            logger.warning("cache_read_failed", key=key, error=type(exc).__name__)
            return None
        if value is None:
            return None
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return str(value)

    def set(self, key: str, value: str, *, ttl_secs: int) -> None:
        if ttl_secs <= 0:
            return
        try:
            self._redis.set(key, value, ex=ttl_secs)
        except redis.RedisError as exc:
            logger.warning("cache_write_failed", key=key, error=type(exc).__name__)


class InMemoryCacheStore:
    """Thread-safe TTL-aware in-memory cache store for deterministic unit tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[str, float]] = {}

    def get(self, key: str) -> str | None:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if now >= expires_at:
                self._entries.pop(key, None)
                return None
            return value

    def set(self, key: str, value: str, *, ttl_secs: int) -> None:
        if ttl_secs <= 0:
            return
        expires_at = self._clock() + ttl_secs
        with self._lock:
            self._entries[key] = (value, expires_at)


class CachingEmbeddingClient:
    """Tier-1 cache decorator for EmbeddingClient (model-scoped SHA-256 key)."""

    def __init__(
        self,
        inner: EmbeddingClient,
        cache: CacheStore,
        *,
        ttl_secs: int = 604800,
        metrics: CacheMetrics | None = None,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._ttl_secs = ttl_secs
        self._metrics = metrics

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        key = embedding_cache_key(self._inner.model_id, text)
        cached = self._cache.get(key)
        if cached is not None:
            try:
                parsed = json.loads(cached)
                if isinstance(parsed, list) and len(parsed) == self._inner.dimensions:
                    if self._metrics is not None:
                        self._metrics.record("embedding", hit=True, model_id=self._inner.model_id)
                    return tuple(float(v) for v in parsed)
            except (ValueError, TypeError):
                pass

        if self._metrics is not None:
            self._metrics.record("embedding", hit=False, model_id=self._inner.model_id)
        vector = self._inner.embed(text)
        self._cache.set(key, json.dumps(list(vector)), ttl_secs=self._ttl_secs)
        return vector


class CachingLLMClient:
    """Tier-2 exact-match cache decorator for LLMClient (zero tokens reported on hit)."""

    def __init__(
        self,
        inner: LLMClient,
        cache: CacheStore,
        *,
        model_id: str,
        ttl_secs: int = 3600,
        metrics: CacheMetrics | None = None,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._model_id = model_id
        self._ttl_secs = ttl_secs
        self._metrics = metrics

    def converse(
        self,
        *,
        messages: Sequence[LLMMessage],
        system_prompt: str,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> LLMResponse:
        key = llm_cache_key(
            model_id=self._model_id,
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        start = time.perf_counter()
        cached = self._cache.get(key)
        if cached is not None:
            try:
                data = json.loads(cached)
                tool_calls = tuple(
                    ToolCall(
                        tool_use_id=str(tc["tool_use_id"]),
                        name=str(tc["name"]),
                        arguments=tc["arguments"] if isinstance(tc["arguments"], dict) else {},
                    )
                    for tc in data.get("tool_calls", [])
                )
                lookup_ms = round((time.perf_counter() - start) * 1000.0, 2)
                if self._metrics is not None:
                    self._metrics.record(
                        "llm",
                        hit=True,
                        model_id=self._model_id,
                        saved_input_tokens=int(data.get("saved_input_tokens", 0)),
                        saved_output_tokens=int(data.get("saved_output_tokens", 0)),
                    )
                return LLMResponse(
                    text=str(data["text"]),
                    tool_calls=tool_calls,
                    stop_reason=str(data["stop_reason"]),
                    usage=TokenUsage(input_tokens=0, output_tokens=0),
                    model_id=str(data.get("model_id", self._model_id)),
                    latency_ms=lookup_ms,
                )
            except (ValueError, KeyError, TypeError):
                pass

        if self._metrics is not None:
            self._metrics.record("llm", hit=False, model_id=self._model_id)
        response = self._inner.converse(
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        if response.stop_reason in _CACHEABLE_STOP_REASONS:
            serialized = json.dumps(
                {
                    "text": response.text,
                    "tool_calls": [
                        {
                            "tool_use_id": tc.tool_use_id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                        for tc in response.tool_calls
                    ],
                    "stop_reason": response.stop_reason,
                    "model_id": response.model_id,
                    "saved_input_tokens": response.usage.input_tokens,
                    "saved_output_tokens": response.usage.output_tokens,
                },
                separators=(",", ":"),
            )
            self._cache.set(key, serialized, ttl_secs=self._ttl_secs)

        return response


class CachingCommuteProvider:
    """Tier-3 time-bucketed cache decorator for external commute providers."""

    def __init__(
        self,
        inner: CommuteProvider,
        cache: CacheStore,
        *,
        ttl_secs: int = 900,
        bucket_mins: int = 15,
        metrics: CacheMetrics | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._ttl_secs = ttl_secs
        self._bucket_mins = bucket_mins
        self._metrics = metrics
        self._now_fn = now_fn

    def get_cbd_commute(self, suburb: SuburbSearchRow) -> CommuteEstimate:
        now = self._now_fn() if self._now_fn is not None else None
        key = commute_cache_key(suburb.slug, now=now, bucket_mins=self._bucket_mins)
        cached = self._cache.get(key)
        if cached is not None:
            try:
                data = json.loads(cached)
                if self._metrics is not None:
                    self._metrics.record("commute", hit=True, suburb=suburb.slug)
                return CommuteEstimate(
                    suburb_name=str(data["suburb_name"]),
                    cbd_commute_mins=int(data["cbd_commute_mins"]),
                    transit_modes=tuple(str(m) for m in data["transit_modes"]),
                    source=str(data["source"]),
                    note=str(data["note"]),
                )
            except (ValueError, KeyError, TypeError):
                pass

        if self._metrics is not None:
            self._metrics.record("commute", hit=False, suburb=suburb.slug)
        estimate = self._inner.get_cbd_commute(suburb)
        # Never pin baseline_db fallbacks in cache when an external PTV lookup failed.
        if estimate.source != "baseline_db":
            serialized = json.dumps(
                {
                    "suburb_name": estimate.suburb_name,
                    "cbd_commute_mins": estimate.cbd_commute_mins,
                    "transit_modes": list(estimate.transit_modes),
                    "source": estimate.source,
                    "note": estimate.note,
                },
                separators=(",", ":"),
            )
            self._cache.set(key, serialized, ttl_secs=self._ttl_secs)
        return estimate
