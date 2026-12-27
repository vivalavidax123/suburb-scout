"""Repository for hashed API key lookup and creation."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.auth import ApiKeyPrincipal
from app.repositories.orm import ApiKeyORM


def _to_principal(row: ApiKeyORM) -> ApiKeyPrincipal:
    return ApiKeyPrincipal(
        id=row.id,
        name=row.name,
        key_prefix=row.key_prefix,
        key_hash=row.key_hash,
        rate_limit_capacity=row.rate_limit_capacity,
        rate_limit_refill_per_sec=row.rate_limit_refill_per_sec,
        is_active=row.is_active,
    )


class ApiKeyRepository:
    """PostgreSQL repository for hashed API key records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        """Fetch an API key principal by its lowercase SHA-256 hex digest."""
        row = self._session.scalar(select(ApiKeyORM).where(ApiKeyORM.key_hash == key_hash.lower()))
        return _to_principal(row) if row is not None else None

    def create_key(
        self,
        *,
        name: str,
        key_prefix: str,
        key_hash: str,
        rate_limit_capacity: int = 20,
        rate_limit_refill_per_sec: float = 0.5,
    ) -> ApiKeyPrincipal:
        """Insert a new hashed API key row and return its domain principal."""
        row = ApiKeyORM(
            name=name,
            key_prefix=key_prefix,
            key_hash=key_hash.lower(),
            rate_limit_capacity=rate_limit_capacity,
            rate_limit_refill_per_sec=rate_limit_refill_per_sec,
            is_active=True,
        )
        self._session.add(row)
        self._session.flush()
        return _to_principal(row)
