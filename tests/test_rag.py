"""Unit tests for Phase 4 RAG domain logic, embeddings, cache keys, and search_suburb_guides."""

import io
import json
import math
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from app.config import Settings
from app.domain.agent import LLMMessage, SuburbSearchRow, ToolCall, ToolSpec
from app.domain.cache import commute_cache_key, embedding_cache_key, llm_cache_key
from app.domain.errors import ServiceUnavailableError
from app.domain.rag import EMBEDDING_DIMENSIONS, RetrievedDocument, reciprocal_rank_fusion
from app.repositories.embeddings import (
    BedrockTitanEmbeddingClient,
    DeterministicHashEmbeddingClient,
)
from app.repositories.orm import SuburbORM
from app.services.indexing import build_suburb_guide_text
from app.services.tools import build_suburb_tools


def _sample_suburb_row(slug: str = "carlton-north", name: str = "Carlton North") -> SuburbSearchRow:
    return SuburbSearchRow(
        slug=slug,
        name=name,
        postcode="3054",
        state="VIC",
        lga="Yarra",
        region="Inner North",
        latitude=-37.785,
        longitude=144.97,
        population=6500,
        cbd_distance_km=4.0,
        cbd_commute_mins=18,
        transit_modes=("tram", "bus"),
        property_type="1br_flat",
        median_weekly_rent=490,
        rent_period="2025-Q4",
        rent_basis="reported",
        crime_rate_per_100k=4200.0,
        crime_year=2025,
        description="Leafy village streets, cafes, and easy tram access to Melbourne University.",
    )


def test_reciprocal_rank_fusion_boosts_dual_matches_and_tie_breaks_by_id() -> None:
    fused = reciprocal_rank_fusion(
        vector_ranks={10: 1, 20: 2, 30: 3},
        text_ranks={20: 1, 30: 2, 40: 3},
        k=60,
    )
    # Doc 20 appears in both (rank 2 + rank 1) -> highest combined RRF score.
    assert fused[0][0] == 20
    assert fused[1][0] == 30
    assert fused[0][1] > fused[1][1]

    # Exact score tie between doc 5 and doc 2 -> doc 2 comes first (id ascending).
    tied = reciprocal_rank_fusion(vector_ranks={5: 1}, text_ranks={2: 1}, k=60)
    assert [doc_id for doc_id, _ in tied] == [2, 5]


def test_reciprocal_rank_fusion_rejects_non_positive_k_and_supports_single_channel() -> None:
    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion({1: 1}, {}, k=0)

    fts_only = reciprocal_rank_fusion({}, {7: 1, 3: 2}, k=60)
    assert [doc_id for doc_id, _ in fts_only] == [7, 3]


def test_deterministic_hash_embedding_unit_norm_and_lexical_overlap() -> None:
    client = DeterministicHashEmbeddingClient()
    assert client.dimensions == EMBEDDING_DIMENSIONS
    assert client.model_id == "local-hash-v1"

    vec_a = client.embed("quiet leafy streets near university cafes")
    vec_b = client.embed("quiet leafy streets near university cafes")
    assert vec_a == vec_b
    assert len(vec_a) == EMBEDDING_DIMENSIONS
    assert math.isclose(math.sqrt(sum(v * v for v in vec_a)), 1.0, rel_tol=1e-6)

    # Empty / punctuation-only text produces zero vector safely.
    assert client.embed("   !!! ") == (0.0,) * EMBEDDING_DIMENSIONS

    # Guide with overlapping lifestyle tokens has higher cosine similarity than unrelated guide.
    guide_leafy = client.embed(
        "Carlton North has quiet leafy village streets, cafes, and easy tram access to university."
    )
    guide_bayside = client.embed(
        "St Kilda is a busy bayside beach precinct with nightlife and coastal boardwalks."
    )
    sim_leafy = sum(a * b for a, b in zip(vec_a, guide_leafy, strict=True))
    sim_bayside = sum(a * b for a, b in zip(vec_a, guide_bayside, strict=True))
    assert sim_leafy > sim_bayside


def test_bedrock_titan_embedding_client_payload_and_errors() -> None:
    expected_vec = [0.001 * (i % 7) for i in range(EMBEDDING_DIMENSIONS)]
    fake_boto = MagicMock()
    fake_boto.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps({"embedding": expected_vec}).encode("utf-8"))
    }

    client = BedrockTitanEmbeddingClient(client=fake_boto)
    result = client.embed("quiet leafy parks")
    assert len(result) == EMBEDDING_DIMENSIONS
    assert result[0] == pytest.approx(expected_vec[0])

    kwargs = fake_boto.invoke_model.call_args.kwargs
    assert kwargs["modelId"] == "amazon.titan-embed-text-v2:0"
    sent_body = json.loads(kwargs["body"])
    assert sent_body == {
        "inputText": "quiet leafy parks",
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": True,
    }

    # Wrong dimensionality raises ServiceUnavailableError.
    fake_boto.invoke_model.return_value = {
        "body": io.BytesIO(json.dumps({"embedding": [0.1, 0.2]}).encode("utf-8"))
    }
    with pytest.raises(ServiceUnavailableError, match="unexpected vector shape"):
        client.embed("bad shape")

    # ClientError is mapped to ServiceUnavailableError.
    fake_boto.invoke_model.side_effect = ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
        "InvokeModel",
    )
    with pytest.raises(ServiceUnavailableError, match="temporarily unavailable"):
        client.embed("throttled")


def test_bedrock_titan_embedding_timeout_budget_is_below_tool_timeout() -> None:
    with patch("app.repositories.embeddings.boto3.Session") as session_cls:
        BedrockTitanEmbeddingClient()
    config = session_cls.return_value.client.call_args.kwargs["config"]

    worst_case_secs = (config.connect_timeout + config.read_timeout) * config.retries[
        "total_max_attempts"
    ]
    # A hung endpoint must fail early enough for the full-text fallback to still run.
    assert worst_case_secs < Settings.model_fields["agent_tool_timeout_secs"].default


def test_build_suburb_guide_text_is_qualitative_only() -> None:
    orm_suburb = SuburbORM(
        slug="carlton-north",
        name="Carlton North",
        name_normalized="carlton north",
        postcode="3054",
        state="VIC",
        lga="Yarra",
        region="Inner North",
        latitude=-37.785,
        longitude=144.97,
        population=6500,
        cbd_distance_km=4.0,
        cbd_commute_mins=18,
        transit_modes=["tram", "bus"],
        description="Leafy village streets, cafes, and easy tram access.",
    )
    title, content = build_suburb_guide_text(orm_suburb)
    assert "Carlton North" in title
    assert "3054" in title
    assert "Inner North" in content
    assert "tram, bus" in content
    assert "$" not in content
    assert "per 100k" not in content.lower()


def test_cache_key_builders_are_deterministic_and_exact() -> None:
    # Embedding key normalizes whitespace and scopes by model_id.
    k1 = embedding_cache_key("local-hash-v1", "  quiet   leafy   streets ")
    k2 = embedding_cache_key("local-hash-v1", "quiet leafy streets")
    k3 = embedding_cache_key("amazon.titan-embed-text-v2:0", "quiet leafy streets")
    assert k1 == k2
    assert k1 != k3
    assert k1.startswith("emb:local-hash-v1:")

    # LLM key is exact-match: "$500" and "$550" MUST produce different keys.
    tool_specs = (ToolSpec("search_suburbs", "desc", {"type": "object"}),)
    llm_500 = llm_cache_key(
        model_id="amazon.nova-micro-v1:0",
        system_prompt="sys",
        messages=(LLMMessage(role="user", text="Suburbs under $500/wk"),),
        tools=tool_specs,
        max_tokens=1024,
        temperature=0.2,
    )
    llm_550 = llm_cache_key(
        model_id="amazon.nova-micro-v1:0",
        system_prompt="sys",
        messages=(LLMMessage(role="user", text="Suburbs under $550/wk"),),
        tools=tool_specs,
        max_tokens=1024,
        temperature=0.2,
    )
    assert llm_500 != llm_550
    assert llm_500.startswith("llm:amazon.nova-micro-v1:0:")

    # Commute key buckets into 15-minute UTC intervals.
    t1 = datetime(2026, 6, 1, 10, 7, 30, tzinfo=UTC)
    t2 = datetime(2026, 6, 1, 10, 14, 59, tzinfo=UTC)
    t3 = datetime(2026, 6, 1, 10, 15, 0, tzinfo=UTC)
    assert commute_cache_key("Carlton-North", now=t1) == "ptv:carlton-north:cbd:20260601-1000"
    assert commute_cache_key("carlton-north", now=t2) == "ptv:carlton-north:cbd:20260601-1000"
    assert commute_cache_key("carlton-north", now=t3) == "ptv:carlton-north:cbd:20260601-1015"
    with pytest.raises(ValueError, match="positive"):
        commute_cache_key("carlton-north", now=t1, bucket_mins=0)


def test_search_suburb_guides_falls_back_to_fts_when_embedding_unavailable() -> None:
    failing_embed = MagicMock()
    failing_embed.model_id = "amazon.titan-embed-text-v2:0"
    failing_embed.dimensions = EMBEDDING_DIMENSIONS
    failing_embed.embed.side_effect = ServiceUnavailableError("Bedrock throttled")

    session_ctx = MagicMock()
    session_factory = MagicMock(return_value=session_ctx)
    session_ctx.__enter__.return_value = MagicMock()

    sample_doc = RetrievedDocument(
        suburb=_sample_suburb_row(),
        title="Carlton North (3054) — Melbourne Suburb Guide",
        content="Leafy village streets and cafes.",
        rrf_score=0.0164,
        vector_rank=None,
        text_rank=1,
    )

    with patch("app.services.tools.SuburbDocumentRepository") as repo_cls:
        repo = repo_cls.return_value
        repo.count_for_model.return_value = 40
        repo.hybrid_search.return_value = [sample_doc]

        registry = build_suburb_tools(
            session_factory,
            commute_provider=MagicMock(),
            embedding_client=failing_embed,
        )
        result = registry.execute(
            ToolCall("call-rag", "search_suburb_guides", {"query": "quiet leafy cafes"})
        )

    assert not result.is_error
    assert result.content["mode"] == "full_text_fallback"
    assert result.content["count"] == 1
    assert result.content["suburbs"][0]["slug"] == "carlton-north"
    assert result.content["suburbs"][0]["median_weekly_rent"] == 490
    assert result.content["suburbs"][0]["rrf_score"] == 0.0164
    assert repo.hybrid_search.call_args.kwargs["query_vector"] is None


def test_search_suburb_guides_returns_tool_error_when_index_is_empty() -> None:
    embed_client = DeterministicHashEmbeddingClient()
    session_ctx = MagicMock()
    session_factory = MagicMock(return_value=session_ctx)
    session_ctx.__enter__.return_value = MagicMock()

    with patch("app.services.tools.SuburbDocumentRepository") as repo_cls:
        repo_cls.return_value.count_for_model.return_value = 0
        registry = build_suburb_tools(
            session_factory,
            commute_provider=MagicMock(),
            embedding_client=embed_client,
        )
        result = registry.execute(
            ToolCall("call-rag", "search_suburb_guides", {"query": "leafy parks"})
        )

    assert result.is_error
    assert "index-guides" in result.content["error"]
