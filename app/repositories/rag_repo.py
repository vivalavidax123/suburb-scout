"""PostgreSQL pgvector + full-text hybrid RAG repository using Reciprocal Rank Fusion."""

from collections.abc import Sequence
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.domain.models import PropertyType
from app.domain.rag import RetrievedDocument, reciprocal_rank_fusion
from app.repositories.orm import SuburbDocumentORM
from app.repositories.suburb_repo import SuburbRepository


class SuburbDocumentRepository:
    """Persists and retrieves qualitative suburb guides via pgvector HNSW + GIN FTS + RRF."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert_documents(self, rows: Sequence[dict[str, Any]]) -> int:
        """Idempotently upsert suburb guide documents keyed on (suburb_id, chunk_index, model)."""
        if not rows:
            return 0

        stmt = pg_insert(SuburbDocumentORM).values(list(rows))
        upsert_stmt = stmt.on_conflict_do_update(
            constraint="uq_suburb_documents_suburb_chunk_model",
            set_={
                "title": stmt.excluded.title,
                "content": stmt.excluded.content,
                "embedding": stmt.excluded.embedding,
                "updated_at": func.now(),
            },
        )
        self._session.execute(upsert_stmt)
        return len(rows)

    def count_for_model(self, embedding_model: str) -> int:
        """Count indexed guide chunks for a specific embedding model."""
        count = self._session.scalar(
            select(func.count(SuburbDocumentORM.id)).where(
                SuburbDocumentORM.embedding_model == embedding_model
            )
        )
        return int(count or 0)

    def _vector_rank(
        self,
        *,
        query_vector: Sequence[float],
        embedding_model: str,
        pool_k: int,
    ) -> dict[int, int]:
        try:
            with self._session.begin_nested():
                self._session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        except SQLAlchemyError:
            pass

        distance = SuburbDocumentORM.embedding.cosine_distance(list(query_vector))
        stmt = (
            select(SuburbDocumentORM.id)
            .where(SuburbDocumentORM.embedding_model == embedding_model)
            .order_by(distance.asc(), SuburbDocumentORM.id.asc())
            .limit(pool_k)
        )
        doc_ids = list(self._session.scalars(stmt).all())
        return {doc_id: rank for rank, doc_id in enumerate(doc_ids, start=1)}

    def _full_text_rank(
        self,
        *,
        query: str,
        embedding_model: str,
        pool_k: int,
    ) -> dict[int, int]:
        # plainto_tsquery already stems, so cast its output instead of passing it through
        # to_tsquery, which would stem a second time. ' & ' only occurs between operands.
        rows = self._session.execute(
            text(
                "SELECT id FROM suburb_documents, "
                "(SELECT replace(plainto_tsquery('english', :q)::text, ' & ', ' | ')::tsquery "
                "AS tsq) AS query "
                "WHERE embedding_model = :model "
                "AND search_tsv @@ query.tsq "
                "ORDER BY ts_rank_cd(search_tsv, query.tsq) DESC, id ASC "
                "LIMIT :limit"
            ),
            {"model": embedding_model, "q": query, "limit": pool_k},
        ).all()
        return {int(row[0]): rank for rank, row in enumerate(rows, start=1)}

    def hybrid_search(
        self,
        *,
        query: str,
        query_vector: Sequence[float] | None,
        embedding_model: str,
        property_type: PropertyType = PropertyType.ONE_BR_FLAT,
        limit: int = 5,
        candidate_pool: int = 20,
    ) -> list[RetrievedDocument]:
        """Run pgvector cosine + OR-semantics FTS over candidate pool and fuse with RRF."""
        pool_k = max(candidate_pool, limit * 4)

        vector_ranks = (
            self._vector_rank(
                query_vector=query_vector,
                embedding_model=embedding_model,
                pool_k=pool_k,
            )
            if query_vector is not None
            else {}
        )
        text_ranks = self._full_text_rank(
            query=query,
            embedding_model=embedding_model,
            pool_k=pool_k,
        )

        fused = reciprocal_rank_fusion(vector_ranks, text_ranks, k=60)[:limit]
        if not fused:
            return []

        top_doc_ids = [doc_id for doc_id, _ in fused]
        docs = self._session.scalars(
            select(SuburbDocumentORM).where(SuburbDocumentORM.id.in_(top_doc_ids))
        ).all()
        docs_by_id = {doc.id: doc for doc in docs}

        suburb_ids = list({doc.suburb_id for doc in docs})
        suburbs_by_id = SuburbRepository(self._session).find_suburbs_by_ids_with_latest_metrics(
            suburb_ids,
            property_type=property_type,
        )

        results: list[RetrievedDocument] = []
        for doc_id, rrf_score in fused:
            doc = docs_by_id.get(doc_id)
            if doc is None:
                continue
            suburb = suburbs_by_id.get(doc.suburb_id)
            if suburb is None:
                continue
            results.append(
                RetrievedDocument(
                    suburb=suburb,
                    title=doc.title,
                    content=doc.content,
                    rrf_score=rrf_score,
                    vector_rank=vector_ranks.get(doc_id),
                    text_rank=text_ranks.get(doc_id),
                )
            )
        return results
