"""Unit tests for Phase 8 evaluation dataset schema, pure metrics, and report rendering."""

import json

from app.domain.models import PropertyType, ScoringProfile
from app.services.agent import AgentRunResult, AgentStepTrace, SuburbRecommendation
from eval.metrics import (
    CachePassStats,
    CaseSpec,
    ExpectedGroundTruth,
    NormalizedToolCall,
    SuburbSnapshot,
    aggregate_run,
    compute_cache_ablation,
    evaluate_case,
    percentile,
)
from eval.report import render_json_report, render_markdown_report
from eval.runner import TOOL_ARG_MODELS, load_dataset, normalize_tool_arguments


def _sample_snapshots() -> dict[str, SuburbSnapshot]:
    return {
        "carlton-north": SuburbSnapshot(
            slug="carlton-north",
            name="Carlton North",
            postcode="3054",
            cbd_commute_mins=18,
            crime_rate_per_100k=4452.0,
            rents_by_property_type={"1br_flat": 490, "2br_flat": 650},
        ),
        "parkville": SuburbSnapshot(
            slug="parkville",
            name="Parkville",
            postcode="3052",
            cbd_commute_mins=15,
            crime_rate_per_100k=5371.8,
            rents_by_property_type={"1br_flat": 485, "2br_flat": 640},
        ),
    }


def _make_rec(
    slug: str,
    name: str,
    postcode: str,
    *,
    rent: int | None = 490,
    crime: float | None = 4452.0,
    commute: int = 18,
    score: float | None = 84.0,
    prop_type: str | None = "1br_flat",
) -> SuburbRecommendation:
    return SuburbRecommendation(
        slug=slug,
        name=name,
        postcode=postcode,
        state="VIC",
        property_type=prop_type,
        median_weekly_rent=rent,
        crime_rate_per_100k=crime,
        cbd_commute_mins=commute,
        overall_score=score,
    )


def test_dataset_has_45_valid_cases_and_valid_pydantic_tool_args() -> None:
    cases = load_dataset()
    assert len(cases) == 45

    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {}
    for item in cases:
        case_id = str(item["id"])
        assert case_id not in seen_ids, f"Duplicate case id: {case_id}"
        seen_ids.add(case_id)

        cat = str(item["category"])
        category_counts[cat] = category_counts.get(cat, 0) + 1

        # Validate profile and property_type enums
        ScoringProfile(str(item["profile"]))
        PropertyType(str(item["property_type"]))

        # Validate every expected tool exists
        for tool_name in item["expected_tools"]:
            assert tool_name in TOOL_ARG_MODELS

        # Validate every offline_script call against the real Pydantic tool model
        script = item["offline_script"]
        assert isinstance(script, list) and len(script) >= 1
        for step in script:
            for call in step:
                model_cls = TOOL_ARG_MODELS[str(call["name"])]
                model_cls.model_validate(dict(call["arguments"]))

        # Validate sql_filter / no_match ground truth specs against SearchSuburbsArgs
        gt_spec = item["ground_truth_spec"]
        if gt_spec["kind"] in {"sql_filter", "no_match"}:
            filter_args = {k: v for k, v in gt_spec.items() if k != "kind"}
            TOOL_ARG_MODELS["search_suburbs"].model_validate(filter_args)

    assert category_counts == {
        "sql_search": 12,
        "profile_commute": 8,
        "compare_score": 8,
        "hybrid_rag": 9,
        "edge_robustness": 8,
    }


def test_percentile_and_argument_normalization() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 95) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0

    norm = normalize_tool_arguments(
        "compare_suburbs",
        {"suburbs": ["Carlton North", "Parkville"], "target_weekly_rent": "500"},
    )
    assert norm["suburbs"] == ["carlton-north", "parkville"]
    assert norm["target_weekly_rent"] == 500
    assert norm["property_type"] == "1br_flat"


def test_evaluate_case_checks_answer_text_card_grounding_and_compare_winner() -> None:
    snaps = _sample_snapshots()

    # 1. Passing compare_winner with valid card grounding and winner named in answer.
    case = CaseSpec(
        id="cmp-test",
        category="compare_score",
        query="Compare Carlton North and Parkville",
        profile="student",
        property_type="1br_flat",
        expected_tools=("compare_suburbs",),
        expected_params={"suburbs": ["carlton-north", "parkville"], "profile": "student"},
    )
    gt = ExpectedGroundTruth(
        kind="compare_winner",
        required_slugs=frozenset({"carlton-north", "parkville"}),
        top_slugs=frozenset({"parkville"}),
    )
    run_res = AgentRunResult(
        answer="Top pick: Parkville (3052), followed by Carlton North (3054).",
        recommendations=(
            _make_rec(
                "parkville", "Parkville", "3052", rent=485, crime=5371.8, commute=15, score=88.0
            ),
            _make_rec(
                "carlton-north",
                "Carlton North",
                "3054",
                rent=490,
                crime=4452.0,
                commute=18,
                score=84.0,
            ),
        ),
        trace=(AgentStepTrace(1, (), 300, 50, 12.0, 0.00002),),
        model_id="amazon.nova-micro-v1:0",
        steps=1,
        total_input_tokens=300,
        total_output_tokens=50,
        total_latency_ms=12.0,
        stopped_reason="end_turn",
        estimated_cost_usd=0.00002,
        pricing_known=True,
    )
    ev = evaluate_case(
        case=case,
        ground_truth=gt,
        run_result=run_res,
        normalized_calls=[
            NormalizedToolCall(
                "compare_suburbs",
                {"suburbs": ["carlton-north", "parkville"], "profile": "student"},
                "ok",
            )
        ],
        snapshots=snaps,
    )
    assert ev.tool_selection_ok is True
    assert ev.parameter_accuracy == 1.0
    assert ev.task_success is True
    assert ev.card_grounding_ok is True

    # 2. Drifted rent fails card_grounding_ok; empty answer fails task_success.
    bad_res = AgentRunResult(
        answer="No suburbs mentioned here.",
        recommendations=(
            _make_rec(
                "parkville", "Parkville", "3052", rent=999, crime=5371.8, commute=15, score=88.0
            ),
            _make_rec(
                "carlton-north",
                "Carlton North",
                "3054",
                rent=490,
                crime=4452.0,
                commute=18,
                score=84.0,
            ),
        ),
        trace=(),
        model_id="amazon.nova-micro-v1:0",
        steps=1,
        total_input_tokens=100,
        total_output_tokens=10,
        total_latency_ms=5.0,
        stopped_reason="end_turn",
    )
    bad_ev = evaluate_case(
        case=case,
        ground_truth=gt,
        run_result=bad_res,
        normalized_calls=[],
        snapshots=snaps,
    )
    assert bad_ev.card_grounding_ok is False
    assert bad_ev.task_success is False
    assert bad_ev.tool_selection_ok is False

    # 3. no_match fails if the answer text invents/mentions a known suburb even with empty cards.
    nm_case = CaseSpec(
        id="nm-test",
        category="edge_robustness",
        query="Under $150/wk",
        profile="student",
        property_type="1br_flat",
        expected_tools=("search_suburbs",),
        expected_params={"max_weekly_rent": 150},
    )
    nm_gt = ExpectedGroundTruth(kind="no_match", expect_empty=True)
    hallucinated_nm = AgentRunResult(
        answer="Try Carlton North (3054)!",
        recommendations=(),
        trace=(),
        model_id="amazon.nova-micro-v1:0",
        steps=1,
        total_input_tokens=100,
        total_output_tokens=10,
        total_latency_ms=5.0,
        stopped_reason="end_turn",
    )
    nm_ev = evaluate_case(
        case=nm_case,
        ground_truth=nm_gt,
        run_result=hallucinated_nm,
        normalized_calls=[NormalizedToolCall("search_suburbs", {"max_weekly_rent": 150}, "ok")],
        snapshots=snaps,
    )
    assert nm_ev.task_success is False


def test_ablation_and_report_rendering_handle_zero_cold_baseline_and_labels() -> None:
    snaps = _sample_snapshots()
    case = CaseSpec("s1", "sql_search", "q", "student", "1br_flat", ("search_suburbs",), {})
    gt = ExpectedGroundTruth(kind="sql_filter", allowed_slugs=frozenset({"parkville"}))
    cold_res = AgentRunResult(
        answer="Recommended suburb: Parkville (3052).",
        recommendations=(
            _make_rec("parkville", "Parkville", "3052", rent=485, crime=5371.8, commute=15),
        ),
        trace=(),
        model_id="amazon.nova-micro-v1:0",
        steps=2,
        total_input_tokens=800,
        total_output_tokens=140,
        total_latency_ms=25.0,
        stopped_reason="end_turn",
        estimated_cost_usd=0.00005032,
        pricing_known=True,
    )
    warm_res = AgentRunResult(
        answer="Recommended suburb: Parkville (3052).",
        recommendations=(
            _make_rec("parkville", "Parkville", "3052", rent=485, crime=5371.8, commute=15),
        ),
        trace=(),
        model_id="amazon.nova-micro-v1:0",
        steps=2,
        total_input_tokens=0,
        total_output_tokens=0,
        total_latency_ms=8.0,
        stopped_reason="end_turn",
        estimated_cost_usd=0.0,
        pricing_known=True,
    )
    calls = [NormalizedToolCall("search_suburbs", {}, "ok")]

    cold_case_ev = evaluate_case(
        case=case, ground_truth=gt, run_result=cold_res, normalized_calls=calls, snapshots=snaps
    )
    warm_case_ev = evaluate_case(
        case=case, ground_truth=gt, run_result=warm_res, normalized_calls=calls, snapshots=snaps
    )
    cold_sum = aggregate_run(
        run_mode="offline-scripted",
        model_id="amazon.nova-micro-v1:0",
        pass_label="cold",
        synthetic_tokens=True,
        cases=[cold_case_ev],
        cache_stats=CachePassStats(0, 2, 0, 0),
    )
    warm_sum = aggregate_run(
        run_mode="offline-scripted",
        model_id="amazon.nova-micro-v1:0",
        pass_label="warm",
        synthetic_tokens=True,
        cases=[warm_case_ev],
        cache_stats=CachePassStats(2, 0, 0, 0),
    )
    ablation = compute_cache_ablation(cold_sum, warm_sum)
    assert ablation.token_reduction_pct == 100.0
    assert ablation.cost_reduction_pct == 100.0

    # Zero cold baseline must not divide by zero.
    zero_ablation = compute_cache_ablation(warm_sum, warm_sum)
    assert zero_ablation.token_reduction_pct == 0.0
    assert zero_ablation.cost_reduction_pct == 0.0

    md = render_markdown_report(runs=[cold_sum, warm_sum], cache_ablations=[ablation])
    assert "offline-scripted" in md
    assert "synthetic" in md
    assert "Card Grounding" in md
    assert "Cache Ablation" in md

    parsed_json = json.loads(
        render_json_report(runs=[cold_sum, warm_sum], cache_ablations=[ablation])
    )
    assert len(parsed_json["runs"]) == 2
    assert parsed_json["cache_ablations"][0]["cost_reduction_pct"] == 100.0
