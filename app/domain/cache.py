"""Framework-free cache store protocol, stats, and deterministic 3-tier key builders."""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from app.domain.agent import LLMMessage, ToolSpec

_WHITESPACE_RE = re.compile(r"\s+")


class CacheStore(Protocol):
    """Port interface for string key-value caches with TTL."""

    def get(self, key: str) -> str | None:
        """Return cached string payload or None on miss/failure."""
        ...

    def set(self, key: str, value: str, *, ttl_secs: int) -> None:
        """Store string payload with a positive TTL in seconds."""
        ...


@dataclass(frozen=True, slots=True)
class CacheTierStats:
    """Hit/miss counters for a single cache tier."""

    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        """Return cache hit ratio in [0.0, 1.0]."""
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total > 0 else 0.0


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_cache_key(model_id: str, text: str) -> str:
    """Build a model-scoped embedding cache key: emb:{model_id}:{sha256(text)}."""
    normalized = _WHITESPACE_RE.sub(" ", text.strip())
    return f"emb:{model_id}:{_sha256_hex(normalized)}"


def _canonical_message(msg: LLMMessage) -> dict[str, Any]:
    return {
        "role": msg.role,
        "text": msg.text,
        "tool_calls": [
            {"id": tc.tool_use_id, "name": tc.name, "args": tc.arguments} for tc in msg.tool_calls
        ],
        "tool_results": [
            {
                "id": tr.tool_use_id,
                "name": tr.name,
                "is_error": tr.is_error,
                "content": tr.content,
            }
            for tr in msg.tool_results
        ],
    }


def llm_cache_key(
    *,
    model_id: str,
    system_prompt: str,
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec],
    max_tokens: int,
    temperature: float,
) -> str:
    """Build an exact-match LLM response cache key (no semantic fuzzing)."""
    payload = {
        "system_prompt": system_prompt,
        "messages": [_canonical_message(m) for m in messages],
        "tools": [
            {"name": t.name, "description": t.description, "schema": t.input_schema} for t in tools
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return f"llm:{model_id}:{_sha256_hex(canonical)}"


def commute_cache_key(
    suburb_slug: str,
    *,
    now: datetime | None = None,
    bucket_mins: int = 15,
) -> str:
    """Build a time-bucketed external commute cache key: ptv:{slug}:cbd:{YYYYMMDD-HHMM}."""
    if bucket_mins <= 0:
        raise ValueError("bucket_mins must be positive.")
    ts = (now if now is not None else datetime.now(UTC)).astimezone(UTC)
    floored_min = (ts.minute // bucket_mins) * bucket_mins
    bucket = ts.replace(minute=floored_min, second=0, microsecond=0).strftime("%Y%m%d-%H%M")
    return f"ptv:{suburb_slug.strip().lower()}:cbd:{bucket}"
