"""PostgreSQL pgvector + Redis integration tests for Phase 4 hybrid RAG and 3-tier caching."""

import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import delete, text

from app.config import get_settings
from app.domain.agent import LLMResponse, TokenUsage, ToolCall
from app.domain.models import PropertyType
from app.main import create_app
from app.repositories.cache import RedisCacheStore
from app.repositories.commute import BaselineCommuteProvider
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.embeddings import DeterministicHashEmbeddingClient
from app.repositories.llm_bedrock import FakeLLMClient
from app.repositories.orm import ApiKeyORM
from app.repositories.rag_repo import SuburbDocumentRepository
from app.services.api_keys import create_api_key_record
from app.services.indexing import SuburbIndexingService


@pytest.mark.integration
def test_suburb_indexing_is_idempotent_and_uses_hnsw_index() -> None:
    """Double indexing yields exactly 40 rows for local-hash-v1 and cosine query uses HNSW."""
    engine = create_db_engine(get_settings().database_url)
    session_factory = create_session_factory(engine)
    embed_client = DeterministicHashEmbeddingClient()

    try:
        with session_factory() as session:
            indexer = SuburbIndexingService(session, embed_client)
            first_count = indexer.index_all_suburbs()
            second_count = indexer.index_all_suburbs()
            assert first_count == 40
            assert second_count == 40

            repo = SuburbDocumentRepository(session)
            assert repo.count_for_model(embed_client.model_id) == 40

            # Force planner away from seqscan + sort (40 rows is tiny) to verify HNSW index usage.
            query_vec = embed_client.embed("quiet leafy streets near university and cafes")
            vec_literal = "[" + ",".join(f"{v:.6f}" for v in query_vec) + "]"
            session.execute(text("SET LOCAL enable_seqscan = off"))
            session.execute(text("SET LOCAL enable_sort = off"))
            plan_rows = session.execute(
                text(
                    "EXPLAIN SELECT id FROM suburb_documents "
                    "WHERE embedding_model = :model "
                    "ORDER BY embedding <=> CAST(:vec AS vector) "
                    "LIMIT 5"
                ),
                {"model": embed_client.model_id, "vec": vec_literal},
            ).all()
            plan_text = "\n".join(str(row[0]) for row in plan_rows)
            assert "ix_suburb_documents_embedding_hnsw" in plan_text
            session.rollback()
    finally:
        engine.dispose()


@pytest.mark.integration
def test_hybrid_search_and_fts_fallback_against_postgres() -> None:
    """Hybrid search and FTS-only fallback return grounded suburb rows with live metrics."""
    engine = create_db_engine(get_settings().database_url)
    session_factory = create_session_factory(engine)
    embed_client = DeterministicHashEmbeddingClient()

    try:
        with session_factory() as session:
            SuburbIndexingService(session, embed_client).index_all_suburbs()
            repo = SuburbDocumentRepository(session)

            query = "quiet leafy streets near university and cafes"
            hybrid_docs = repo.hybrid_search(
                query=query,
                query_vector=embed_client.embed(query),
                embedding_model=embed_client.model_id,
                property_type=PropertyType.ONE_BR_FLAT,
                limit=5,
            )
            assert len(hybrid_docs) == 5
            assert all(doc.rrf_score > 0 for doc in hybrid_docs)
            assert all(doc.suburb.median_weekly_rent is not None for doc in hybrid_docs)
            assert all(doc.suburb.crime_rate_per_100k is not None for doc in hybrid_docs)

            fts_docs = repo.hybrid_search(
                query=query,
                query_vector=None,
                embedding_model=embed_client.model_id,
                property_type=PropertyType.ONE_BR_FLAT,
                limit=5,
            )
            assert len(fts_docs) > 0
            assert all(doc.vector_rank is None for doc in fts_docs)
            assert all(doc.text_rank is not None for doc in fts_docs)
    finally:
        engine.dispose()


@pytest.mark.integration
def test_full_text_search_stems_query_words_only_once() -> None:
    """A word whose stem is itself stemmable ('diverse' -> 'divers') still matches."""
    engine = create_db_engine(get_settings().database_url)
    session_factory = create_session_factory(engine)
    embed_client = DeterministicHashEmbeddingClient()

    try:
        with session_factory() as session:
            SuburbIndexingService(session, embed_client).index_all_suburbs()
            docs = SuburbDocumentRepository(session).hybrid_search(
                query="diverse",
                query_vector=None,
                embedding_model=embed_client.model_id,
                limit=10,
            )
            assert {doc.suburb.slug for doc in docs} >= {"brunswick", "footscray", "sunshine"}
    finally:
        engine.dispose()


@pytest.mark.integration
def test_chat_with_search_suburb_guides_and_redis_cache() -> None:
    """POST /v1/chat uses search_suburb_guides and hits Redis cache on repeated calls."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    embed_client = DeterministicHashEmbeddingClient()

    created_key_id: int | None = None
    existing_emb_keys = set(redis_client.keys("emb:local-hash-v1:*"))
    existing_llm_keys = set(redis_client.keys(f"llm:{settings.bedrock_model_id}:*"))

    try:
        with session_factory() as session:
            SuburbIndexingService(session, embed_client).index_all_suburbs()
            raw_key, principal = create_api_key_record(
                session,
                name="phase4-rag-cache-integration",
                capacity=10,
                refill_per_sec=1.0,
            )
            created_key_id = principal.id

        # FakeLLMClient has ONLY 2 responses (for the 1st chat request).
        # The 2nd identical chat request MUST be served entirely from Redis LLM cache.
        llm = FakeLLMClient(
            [
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            tool_use_id="call-rag-1",
                            name="search_suburb_guides",
                            arguments={
                                "query": "quiet leafy streets near university and cafes",
                                "property_type": "1br_flat",
                                "limit": 3,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=280, output_tokens=45),
                    model_id=settings.bedrock_model_id,
                    latency_ms=110.0,
                ),
                LLMResponse(
                    text=(
                        "Based on the suburb guides, Carlton North and Parkville match your "
                        "preference for leafy streets near universities and cafes."
                    ),
                    tool_calls=(),
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=510, output_tokens=60),
                    model_id=settings.bedrock_model_id,
                    latency_ms=140.0,
                ),
            ]
        )

        app = create_app(
            settings=settings,
            engine=engine,
            redis_client=redis_client,
            llm_client=llm,
            commute_provider=BaselineCommuteProvider(),
            embedding_client=embed_client,
            cache_store=RedisCacheStore(redis_client),
        )

        payload = {
            "message": "I want quiet leafy streets near university and cafes",
            "profile": "student",
            "property_type": "1br_flat",
        }
        headers = {"X-API-Key": raw_key}

        with TestClient(app) as client:
            resp1 = client.post("/v1/chat", headers=headers, json=payload)
            assert resp1.status_code == 200, resp1.text
            body1 = resp1.json()
            assert body1["usage"]["steps"] == 2
            assert body1["usage"]["total_input_tokens"] == 790
            assert body1["usage"]["total_output_tokens"] == 105
            assert body1["trace"][0]["tool_calls"][0]["tool_name"] == "search_suburb_guides"
            assert body1["trace"][0]["tool_calls"][0]["status"] == "ok"
            assert len(body1["recommendations"]) > 0

            # Second identical request hits Redis for both LLM turns AND embedding lookup.
            resp2 = client.post("/v1/chat", headers=headers, json=payload)
            assert resp2.status_code == 200, resp2.text
            body2 = resp2.json()
            assert body2["answer"] == body1["answer"]
            assert body2["usage"]["total_input_tokens"] == 0
            assert body2["usage"]["total_output_tokens"] == 0

            snapshot = app.state.cache_metrics.snapshot()
            assert snapshot["llm"].hits >= 2
            assert snapshot["embedding"].hits >= 1
    finally:
        new_emb_keys = set(redis_client.keys("emb:local-hash-v1:*")) - existing_emb_keys
        new_llm_keys = (
            set(redis_client.keys(f"llm:{settings.bedrock_model_id}:*")) - existing_llm_keys
        )
        for key in new_emb_keys | new_llm_keys:
            redis_client.delete(key)
        if created_key_id is not None:
            redis_client.delete(f"rl:tb:{created_key_id}")
            with session_factory() as cleanup_session:
                cleanup_session.execute(delete(ApiKeyORM).where(ApiKeyORM.id == created_key_id))
                cleanup_session.commit()
        redis_client.close()
        engine.dispose()
