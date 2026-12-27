"""Framework-free port protocols for rate limiting, API key lookup, and readiness."""

from dataclasses import dataclass
from typing import Protocol

from app.domain.auth import ApiKeyPrincipal


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a single token-bucket rate limit check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_secs: int


class RateLimiter(Protocol):
    """Port interface for atomic token-bucket rate limiters."""

    def check(
        self,
        key: str,
        *,
        capacity: int,
        refill_per_sec: float,
    ) -> RateLimitDecision:
        """Consume one token for key if available and return the rate-limit decision."""
        ...


class ApiKeyLookup(Protocol):
    """Port interface for resolving an API key principal from its SHA-256 hash."""

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        """Look up an API key principal by its lowercase SHA-256 hex digest."""
        ...


class ReadinessChecker(Protocol):
    """Port interface for probing backing service readiness."""

    def check(self) -> dict[str, str]:
        """Return a mapping of dependency name to 'ok' or 'error'."""
        ...
