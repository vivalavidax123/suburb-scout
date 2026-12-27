"""Service and CLI for creating hashed API keys."""

import argparse
import math
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.config import get_settings
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.repositories.api_key_repo import ApiKeyRepository
from app.repositories.db import create_db_engine, create_session_factory

_MAX_NAME_LENGTH = 100  # matches api_keys.name


def create_api_key_record(
    session: Session,
    *,
    name: str,
    capacity: int = 20,
    refill_per_sec: float = 0.5,
) -> tuple[str, ApiKeyPrincipal]:
    """Generate a new API key, persist only its SHA-256 hash, and return (raw_key, principal)."""
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("API key name must not be empty.")
    if len(cleaned_name) > _MAX_NAME_LENGTH:
        raise ValueError(f"API key name must be at most {_MAX_NAME_LENGTH} characters.")
    if capacity <= 0:
        raise ValueError("rate_limit_capacity must be positive.")
    if not math.isfinite(refill_per_sec) or refill_per_sec <= 0.0:
        raise ValueError("rate_limit_refill_per_sec must be finite and positive.")

    raw_key, key_prefix, key_hash = generate_api_key()
    repo = ApiKeyRepository(session)
    principal = repo.create_key(
        name=cleaned_name,
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=capacity,
        rate_limit_refill_per_sec=refill_per_sec,
    )
    session.commit()
    return raw_key, principal


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an API key and store only its SHA-256 hash in PostgreSQL."
    )
    parser.add_argument("--name", required=True, help="Client label (e.g. local-dev).")
    parser.add_argument(
        "--capacity",
        type=int,
        default=20,
        help="Token-bucket burst capacity (default: 20).",
    )
    parser.add_argument(
        "--refill-per-sec",
        type=float,
        default=0.5,
        help="Token-bucket refill rate in tokens/sec (default: 0.5 = 30 req/min).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for provisioning a new API key."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as session:
            raw_key, principal = create_api_key_record(
                session,
                name=args.name,
                capacity=args.capacity,
                refill_per_sec=args.refill_per_sec,
            )
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        engine.dispose()

    print(
        f"Created API key id={principal.id} name={principal.name!r} prefix={principal.key_prefix}"
    )
    print(f"X-API-Key: {raw_key}")
    print("Save this key now; only its SHA-256 hash is stored in the database.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
