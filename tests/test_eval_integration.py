"""PostgreSQL integration test validating all 45 eval ground truths and offline cache ablation."""

import pytest

from app.config import get_settings
from app.domain.models import PropertyType, ScoringProfile
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.embeddings import DeterministicHashEmbeddingClient
from app.services.indexing import SuburbIndexingService
from eval.ground_truth import compute_ground_truth
from eval.runner import load_dataset, run_benchmark


@pytest.mark.integration
def test_all_45_eval_cases_have_valid_sql_ground_truth_and_pass_offline_ablation() -> None:
    """Validate dynamic SQL ground truth for all 45 queries and run Cold/Warm offline ablation."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as session:
            # Ensure local-hash-v1 guides are indexed (idempotent).
            SuburbIndexingService(session, DeterministicHashEmbeddingClient()).index_all_suburbs()

            for item in load_dataset():
                gt = compute_ground_truth(
                    session,
                    dict(item["ground_truth_spec"]),
                    default_profile=ScoringProfile(str(item["profile"])),
                    default_property_type=PropertyType(str(item["property_type"])),
                )
                if gt.expect_empty:
                    assert len(gt.allowed_slugs) == 0, f"Expected empty GT for {item['id']}"
                else:
                    assert len(gt.allowed_slugs) > 0, f"Expected non-empty GT for {item['id']}"
    finally:
        engine.dispose()

    runs, ablations = run_benchmark(mode="offline", ablation_cache=True)
    assert len(runs) == 2
    assert len(ablations) == 1

    cold, warm = runs[0], runs[1]
    assert cold.total_cases == 45
    assert warm.total_cases == 45
    assert cold.failed_exceptions == 0
    assert warm.failed_exceptions == 0
    assert cold.tool_selection_rate == 1.0
    assert cold.avg_parameter_accuracy == 1.0
    assert cold.task_success_rate == 1.0, [c for c in cold.cases if not c.task_success]
    assert cold.card_grounding_rate == 1.0
    assert warm.task_success_rate == 1.0
    assert warm.card_grounding_rate == 1.0

    # Warm pass must hit LLM cache on all turns -> 100% token & synthetic cost reduction.
    assert warm.total_input_tokens == 0
    assert warm.total_output_tokens == 0
    assert warm.total_cost_usd == 0.0
    assert ablations[0].token_reduction_pct == 100.0
    assert ablations[0].cost_reduction_pct == 100.0
    assert warm.cache_stats is not None
    assert warm.cache_stats.llm_hits > 0
    assert warm.cache_stats.llm_misses == 0
