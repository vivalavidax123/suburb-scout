"""Atomic Redis Lua token-bucket rate limiter and in-memory test implementation."""

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import redis

from app.domain.errors import ServiceUnavailableError
from app.domain.ports import RateLimitDecision

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_sec = tonumber(ARGV[2])

local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local state = redis.call('HMGET', key, 'tokens', 'last_refill_ms')
local tokens = tonumber(state[1])
local last_refill_ms = tonumber(state[2])

if tokens == nil or last_refill_ms == nil then
    tokens = capacity
    last_refill_ms = now_ms
else
    local elapsed_ms = math.max(0, now_ms - last_refill_ms)
    local refilled = tokens + (elapsed_ms / 1000.0) * refill_per_sec
    tokens = math.min(capacity, refilled)
end

local allowed = 0
local retry_after_ms = 0

if tokens >= 1.0 then
    tokens = tokens - 1.0
    allowed = 1
else
    local needed = 1.0 - tokens
    retry_after_ms = math.ceil((needed / refill_per_sec) * 1000.0)
end

local ttl_ms = math.max(60000, math.ceil((capacity / refill_per_sec) * 2000.0))
redis.call('HSET', key, 'tokens', string.format('%.6f', tokens), 'last_refill_ms', tostring(now_ms))
redis.call('PEXPIRE', key, ttl_ms)

return {allowed, math.floor(tokens), retry_after_ms}
"""


def _validate_bucket_params(capacity: int, refill_per_sec: float) -> None:
    if capacity <= 0:
        raise ValueError("Rate limit capacity must be positive.")
    if not math.isfinite(refill_per_sec) or refill_per_sec <= 0.0:
        raise ValueError("Rate limit refill_per_sec must be finite and positive.")


class RedisTokenBucketRateLimiter:
    """Atomic Redis token-bucket rate limiter backed by a single Lua script."""

    def __init__(self, redis_client: redis.Redis, *, key_prefix: str = "rl:tb") -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix
        self._script: Any = redis_client.register_script(_TOKEN_BUCKET_LUA)

    def check(
        self,
        key: str,
        *,
        capacity: int,
        refill_per_sec: float,
    ) -> RateLimitDecision:
        """Atomically refill and consume 1 token in Redis; fail-closed on Redis errors."""
        _validate_bucket_params(capacity, refill_per_sec)
        redis_key = f"{self._key_prefix}:{key}"

        try:
            raw_result = self._script(
                keys=[redis_key],
                args=[str(capacity), str(refill_per_sec)],
            )
        except redis.RedisError as exc:
            raise ServiceUnavailableError(
                "Rate limiter backend is temporarily unavailable."
            ) from exc

        allowed = int(raw_result[0]) == 1
        remaining = max(0, int(raw_result[1]))
        retry_after_ms = max(0, int(raw_result[2]))
        retry_after_secs = 0 if allowed else max(1, math.ceil(retry_after_ms / 1000.0))

        return RateLimitDecision(
            allowed=allowed,
            limit=capacity,
            remaining=remaining,
            retry_after_secs=retry_after_secs,
        )


class InMemoryTokenBucketRateLimiter:
    """Thread-safe in-memory token bucket matching Redis Lua semantics for unit tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def check(
        self,
        key: str,
        *,
        capacity: int,
        refill_per_sec: float,
    ) -> RateLimitDecision:
        """Consume 1 token using an injectable clock for deterministic testing."""
        _validate_bucket_params(capacity, refill_per_sec)
        now = self._clock()

        with self._lock:
            existing = self._buckets.get(key)
            if existing is None:
                tokens = float(capacity)
            else:
                prev_tokens, last_refill = existing
                elapsed = max(0.0, now - last_refill)
                tokens = min(float(capacity), prev_tokens + elapsed * refill_per_sec)

            if tokens >= 1.0:
                tokens -= 1.0
                allowed = True
                retry_after_secs = 0
            else:
                allowed = False
                needed = 1.0 - tokens
                retry_after_secs = max(1, math.ceil(needed / refill_per_sec))

            self._buckets[key] = (tokens, now)

        return RateLimitDecision(
            allowed=allowed,
            limit=capacity,
            remaining=max(0, math.floor(tokens)),
            retry_after_secs=retry_after_secs,
        )
