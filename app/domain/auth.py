"""Pure API key generation, SHA-256 hashing, and constant-time verification."""

import hashlib
import hmac
import secrets
from dataclasses import dataclass

API_KEY_PREFIX_LENGTH = 12


@dataclass(frozen=True, slots=True)
class ApiKeyPrincipal:
    """Authenticated API client metadata resolved from an API key hash."""

    id: int
    name: str
    key_prefix: str
    key_hash: str
    rate_limit_capacity: int
    rate_limit_refill_per_sec: float
    is_active: bool


def hash_api_key(raw_key: str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def verify_api_key_hash(raw_key: str, expected_hash: str) -> bool:
    """Verify a raw API key against its stored SHA-256 digest in constant time."""
    return hmac.compare_digest(hash_api_key(raw_key), expected_hash.lower())


def generate_api_key(prefix: str = "ss_") -> tuple[str, str, str]:
    """Generate a high-entropy API key and return (raw_key, key_prefix, key_hash)."""
    raw_key = f"{prefix}{secrets.token_urlsafe(32)}"
    key_prefix = raw_key[:API_KEY_PREFIX_LENGTH]
    return raw_key, key_prefix, hash_api_key(raw_key)
