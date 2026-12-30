"""Idempotent suburb guide indexing service and CLI entrypoint."""

import argparse
from collections.abc import Sequence

import redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.domain.rag import EmbeddingClient
from app.repositories.cache import CachingEmbeddingClient, RedisCacheStore
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.embeddings import (
    BedrockTitanEmbeddingClient,
    DeterministicHashEmbeddingClient,
)
from app.repositories.orm import SuburbORM
from app.repositories.rag_repo import SuburbDocumentRepository


def build_suburb_guide_text(suburb: SuburbORM) -> tuple[str, str]:
    """Build qualitative-only guide text (no rent or crime numbers that could drift)."""
    title = f"{suburb.name} ({suburb.postcode}) — Melbourne Suburb Guide"
    modes = ", ".join(suburb.transit_modes) if suburb.transit_modes else "local transport"
    content = (
        f"{suburb.name} is located in the {suburb.region} region of Melbourne "
        f"(LGA: {suburb.lga}, postcode {suburb.postcode}, {suburb.state}). "
        f"Public transport access includes {modes}. "
        f"{suburb.description}"
    )
    return title, content


class SuburbIndexingService:
    """Generates embeddings for all suburbs and idempotently upserts suburb_documents."""

    def __init__(self, session: Session, embedding_client: EmbeddingClient) -> None:
        self._session = session
        self._embedding_client = embedding_client
        self._repo = SuburbDocumentRepository(session)

    def index_all_suburbs(self) -> int:
        """Index every suburb in the database under the active embedding model."""
        suburbs = list(
            self._session.scalars(select(SuburbORM).order_by(SuburbORM.name_normalized.asc())).all()
        )
        if not suburbs:
            return 0

        rows = []
        for suburb in suburbs:
            title, content = build_suburb_guide_text(suburb)
            vector = self._embedding_client.embed(f"{title}\n{content}")
            rows.append(
                {
                    "suburb_id": suburb.id,
                    "chunk_index": 0,
                    "title": title,
                    "content": content,
                    "embedding_model": self._embedding_client.model_id,
                    "embedding": list(vector),
                }
            )

        upserted = self._repo.upsert_documents(rows)
        self._session.commit()
        return upserted


def _build_parser(default_provider: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotently index qualitative Melbourne suburb guides for hybrid RAG."
    )
    parser.add_argument(
        "--provider",
        choices=("local", "bedrock"),
        default=default_provider,
        help=f"Embedding provider to use (default: {default_provider}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for indexing suburb guides into PostgreSQL pgvector."""
    settings = get_settings()
    args = _build_parser(settings.embedding_provider).parse_args(argv)

    embedding_client: EmbeddingClient
    if args.provider == "bedrock":
        embedding_client = BedrockTitanEmbeddingClient(
            model_id=settings.bedrock_embedding_model_id,
            dimensions=settings.embedding_dimensions,
            region_name=settings.aws_region,
            profile_name=settings.aws_profile,
        )
    else:
        embedding_client = DeterministicHashEmbeddingClient(
            dimensions=settings.embedding_dimensions,
        )

    redis_client: redis.Redis | None = None
    if settings.cache_enabled:
        redis_client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        embedding_client = CachingEmbeddingClient(
            embedding_client,
            RedisCacheStore(redis_client),
            ttl_secs=settings.cache_embedding_ttl_secs,
        )

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            count = SuburbIndexingService(session, embedding_client).index_all_suburbs()
    finally:
        engine.dispose()
        if redis_client is not None:
            redis_client.close()

    print(f"Indexed {count} suburb guide(s) with embedding_model={embedding_client.model_id!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
