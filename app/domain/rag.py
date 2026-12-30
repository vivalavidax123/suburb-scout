"""Framework-free domain contracts for embeddings, hybrid RAG retrieval, and RRF."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from app.domain.agent import SuburbSearchRow

EMBEDDING_DIMENSIONS = 1024


class EmbeddingClient(Protocol):
    """Port interface for converting text into fixed-length dense vectors."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the embedding model (used for cache and index scoping)."""
        ...

    @property
    def dimensions(self) -> int:
        """Vector dimensionality returned by embed()."""
        ...

    def embed(self, text: str) -> tuple[float, ...]:
        """Compute a normalized dense embedding vector for the input text."""
        ...


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """Hybrid retrieval result pairing a suburb guide with live suburb metrics."""

    suburb: SuburbSearchRow
    title: str
    content: str
    rrf_score: float
    vector_rank: int | None
    text_rank: int | None


def reciprocal_rank_fusion(
    vector_ranks: Mapping[int, int],
    text_ranks: Mapping[int, int],
    *,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse 1-based vector and full-text rank maps via Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")

    scores: dict[int, float] = {}
    for doc_id, rank in vector_ranks.items():
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    for doc_id, rank in text_ranks.items():
        scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
