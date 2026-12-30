"""Framework-free evaluation scoring, percentiles, and cache/model ablation aggregation."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.services.agent import AgentRunResult


@dataclass(frozen=True, slots=True)
class SuburbSnapshot:
    """Live database snapshot for verifying recommendation card grounding."""

    slug: str
    name: str
    postcode: str
    cbd_commute_mins: int
    crime_rate_per_100k: float | None
    rents_by_property_type: Mapping[str, int | None]


@dataclass(frozen=True, slots=True)
class ExpectedGroundTruth:
    """Dynamic SQL/domain ground truth computed for one benchmark case."""

    kind: str
    allowed_slugs: frozenset[str] = frozenset()
    hard_filter_slugs: frozenset[str] | None = None
    required_slugs: frozenset[str] = frozenset()
    top_slugs: frozenset[str] = frozenset()
    expect_empty: bool = False
    require_error_recovery: bool = False


@dataclass(frozen=True, slots=True)
class NormalizedToolCall:
    """Tool invocation record with Pydantic-normalized arguments for scoring."""

    tool_name: str
    arguments: Mapping[str, Any]
    status: str


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """Normalized benchmark case definition consumed by metrics.py."""

    id: str
    category: str
    query: str
    profile: str
    property_type: str
    expected_tools: tuple[str, ...]
    expected_params: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    """Per-case scoring and telemetry record."""

    case_id: str
    category: str
    tool_selection_ok: bool
    parameter_accuracy: float
    task_success: bool
    card_grounding_ok: bool
    latency_ms: float
    steps: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    pricing_known: bool
    stopped_reason: str
    recommended_slugs: tuple[str, ...]
    error: str | None = None
    failure_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CategorySummary:
    """Aggregated evaluation metrics for a single query category."""

    category: str
    total_cases: int
    tool_selection_rate: float
    avg_parameter_accuracy: float
    task_success_rate: float
    card_grounding_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


@dataclass(frozen=True, slots=True)
class CachePassStats:
    """Per-pass cache hits and misses across tiers."""

    llm_hits: int
    llm_misses: int
    embedding_hits: int
    embedding_misses: int


@dataclass(frozen=True, slots=True)
class EvalRunSummary:
    """Aggregate metrics across all cases for a single benchmark pass."""

    run_mode: str
    model_id: str
    pass_label: str
    synthetic_tokens: bool
    total_cases: int
    failed_exceptions: int
    tool_selection_rate: float
    avg_parameter_accuracy: float
    task_success_rate: float
    card_grounding_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_cost_usd: float
    all_pricing_known: bool
    cache_stats: CachePassStats | None
    by_category: tuple[CategorySummary, ...]
    cases: tuple[CaseEvaluation, ...]


@dataclass(frozen=True, slots=True)
class CacheAblationDelta:
    """Cold vs Warm cache ablation comparison."""

    cold: EvalRunSummary
    warm: EvalRunSummary
    token_reduction_pct: float
    cost_reduction_pct: float
    latency_delta_ms: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]; returns 0.0 for empty sequences."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def _param_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return {str(v).strip().lower() for v in actual} == {
            str(v).strip().lower() for v in expected
        }
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    return bool(actual == expected)


def _score_parameters(
    expected_params: Mapping[str, Any],
    calls: Sequence[NormalizedToolCall],
    expected_tools: Sequence[str],
) -> float:
    if not expected_params:
        return 1.0
    target_tools = set(expected_tools)
    candidates = [
        call
        for call in calls
        if call.status == "ok" and (not target_tools or call.tool_name in target_tools)
    ]
    if not candidates:
        return 0.0

    best = 0.0
    total = len(expected_params)
    for call in candidates:
        matched = sum(
            1
            for key, exp_val in expected_params.items()
            if key in call.arguments and _param_matches(call.arguments[key], exp_val)
        )
        best = max(best, matched / total)
    return round(best, 4)


def _answer_mentions_suburb(answer: str, snapshot: SuburbSnapshot) -> bool:
    formatted = f"{snapshot.name} ({snapshot.postcode})"
    if formatted.lower() in answer.lower():
        return True
    if snapshot.slug == "melbourne":
        return bool(re.search(r"\bmelbourne\s*\(3000\)", answer, re.IGNORECASE))
    pattern = rf"(?<![A-Za-z0-9]){re.escape(snapshot.name)}(?![A-Za-z0-9])"
    return bool(re.search(pattern, answer, re.IGNORECASE))


def _answer_mentions_any_known_suburb(
    answer: str,
    snapshots: Mapping[str, SuburbSnapshot],
) -> list[str]:
    found: list[str] = []
    for slug, snap in snapshots.items():
        if f"{snap.name} ({snap.postcode})".lower() in answer.lower():
            found.append(slug)
    return found


def evaluate_case(
    *,
    case: CaseSpec,
    ground_truth: ExpectedGroundTruth,
    run_result: AgentRunResult,
    normalized_calls: Sequence[NormalizedToolCall],
    snapshots: Mapping[str, SuburbSnapshot],
) -> CaseEvaluation:
    """Evaluate a single completed AgentRunResult against its SQL/domain ground truth."""
    notes: list[str] = []

    ok_tool_names = {call.tool_name for call in normalized_calls if call.status == "ok"}
    has_error_call = any(call.status == "error" for call in normalized_calls)

    missing_tools = [t for t in case.expected_tools if t not in ok_tool_names]
    tool_selection_ok = len(missing_tools) == 0
    if not tool_selection_ok:
        notes.append(f"missing_ok_tools={missing_tools}")
    if ground_truth.require_error_recovery and not has_error_call:
        tool_selection_ok = False
        notes.append("missing_error_recovery_step")

    parameter_accuracy = _score_parameters(
        case.expected_params,
        normalized_calls,
        case.expected_tools,
    )
    if parameter_accuracy < 1.0:
        notes.append(f"parameter_accuracy={parameter_accuracy}")

    # Card grounding: every returned card matches live DB snapshot for its (slug, property_type).
    card_grounding_ok = True
    for rec in run_result.recommendations:
        snap = snapshots.get(rec.slug)
        if snap is None:
            card_grounding_ok = False
            notes.append(f"unknown_card_slug={rec.slug}")
            continue
        if rec.cbd_commute_mins != snap.cbd_commute_mins:
            card_grounding_ok = False
            notes.append(f"commute_mismatch={rec.slug}")
        if (
            rec.crime_rate_per_100k is not None
            and snap.crime_rate_per_100k is not None
            and not math.isclose(rec.crime_rate_per_100k, snap.crime_rate_per_100k, abs_tol=0.05)
        ):
            card_grounding_ok = False
            notes.append(f"crime_mismatch={rec.slug}")
        if rec.median_weekly_rent is not None and rec.property_type is not None:
            expected_rent = snap.rents_by_property_type.get(rec.property_type)
            if expected_rent is not None and rec.median_weekly_rent != expected_rent:
                card_grounding_ok = False
                notes.append(f"rent_mismatch={rec.slug}:{rec.property_type}")

    rec_slugs = tuple(rec.slug for rec in run_result.recommendations)
    answer = run_result.answer or ""

    # Task success checks BOTH recommendations and answer text.
    task_success = False
    kind = ground_truth.kind
    if kind == "sql_filter":
        all_valid = bool(rec_slugs) and all(s in ground_truth.allowed_slugs for s in rec_slugs)
        mentioned = any(
            s in snapshots and _answer_mentions_suburb(answer, snapshots[s]) for s in rec_slugs
        )
        task_success = all_valid and mentioned
        if not task_success:
            notes.append(f"sql_filter_failed:recs={list(rec_slugs)}")
    elif kind == "no_match":
        mentioned_in_answer = _answer_mentions_any_known_suburb(answer, snapshots)
        task_success = len(rec_slugs) == 0 and len(mentioned_in_answer) == 0
        if not task_success:
            notes.append(f"no_match_failed:recs={list(rec_slugs)},ans={mentioned_in_answer}")
    elif kind in {"suburb_lookup", "error_recovery"}:
        has_required = ground_truth.required_slugs.issubset(set(rec_slugs))
        mentioned = all(
            s in snapshots and _answer_mentions_suburb(answer, snapshots[s])
            for s in ground_truth.required_slugs
        )
        recovery_ok = (not ground_truth.require_error_recovery) or (
            has_error_call and bool(ok_tool_names)
        )
        task_success = has_required and mentioned and recovery_ok
        if not task_success:
            notes.append(f"{kind}_failed:recs={list(rec_slugs)}")
    elif kind == "compare_winner":
        has_required = ground_truth.required_slugs.issubset(set(rec_slugs))
        scored_cards = [r for r in run_result.recommendations if r.overall_score is not None]
        if scored_cards and ground_truth.top_slugs:
            max_score = max(float(r.overall_score or 0.0) for r in scored_cards)
            top_cards = [
                r
                for r in scored_cards
                if math.isclose(float(r.overall_score or 0.0), max_score, abs_tol=1e-6)
            ]
            winner_slugs = {r.slug for r in top_cards}
            winner_matches = bool(winner_slugs & ground_truth.top_slugs)
            winner_mentioned = any(
                s in snapshots and _answer_mentions_suburb(answer, snapshots[s])
                for s in (winner_slugs & ground_truth.top_slugs)
            )
            task_success = has_required and winner_matches and winner_mentioned
        if not task_success:
            notes.append(f"compare_winner_failed:recs={list(rec_slugs)}")
    elif kind == "rag_keywords":
        has_hit = any(s in ground_truth.allowed_slugs for s in rec_slugs)
        hard_ok = ground_truth.hard_filter_slugs is None or (
            bool(rec_slugs) and all(s in ground_truth.hard_filter_slugs for s in rec_slugs)
        )
        mentioned = any(
            s in snapshots and _answer_mentions_suburb(answer, snapshots[s]) for s in rec_slugs
        )
        task_success = bool(rec_slugs) and has_hit and hard_ok and mentioned
        if not task_success:
            notes.append(f"rag_keywords_failed:recs={list(rec_slugs)}")
    else:
        notes.append(f"unknown_ground_truth_kind={kind}")

    return CaseEvaluation(
        case_id=case.id,
        category=case.category,
        tool_selection_ok=tool_selection_ok,
        parameter_accuracy=parameter_accuracy,
        task_success=task_success,
        card_grounding_ok=card_grounding_ok,
        latency_ms=run_result.total_latency_ms,
        steps=run_result.steps,
        input_tokens=run_result.total_input_tokens,
        output_tokens=run_result.total_output_tokens,
        estimated_cost_usd=run_result.estimated_cost_usd,
        pricing_known=run_result.pricing_known,
        stopped_reason=run_result.stopped_reason,
        recommended_slugs=rec_slugs,
        failure_notes=tuple(notes),
    )


def aggregate_run(
    *,
    run_mode: str,
    model_id: str,
    pass_label: str,
    synthetic_tokens: bool,
    cases: Sequence[CaseEvaluation],
    cache_stats: CachePassStats | None = None,
) -> EvalRunSummary:
    """Aggregate per-case evaluations into overall and per-category summaries."""
    total = len(cases)
    if total == 0:
        return EvalRunSummary(
            run_mode=run_mode,
            model_id=model_id,
            pass_label=pass_label,
            synthetic_tokens=synthetic_tokens,
            total_cases=0,
            failed_exceptions=0,
            tool_selection_rate=0.0,
            avg_parameter_accuracy=0.0,
            task_success_rate=0.0,
            card_grounding_rate=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            avg_latency_ms=0.0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_cost_usd=0.0,
            avg_cost_usd=0.0,
            all_pricing_known=True,
            cache_stats=cache_stats,
            by_category=(),
            cases=(),
        )

    latencies = [c.latency_ms for c in cases]
    total_in = sum(c.input_tokens for c in cases)
    total_out = sum(c.output_tokens for c in cases)
    total_cost = round(sum(c.estimated_cost_usd for c in cases), 8)

    categories: dict[str, list[CaseEvaluation]] = {}
    for c in cases:
        categories.setdefault(c.category, []).append(c)

    cat_summaries = tuple(
        CategorySummary(
            category=cat,
            total_cases=len(items),
            tool_selection_rate=round(sum(1 for x in items if x.tool_selection_ok) / len(items), 4),
            avg_parameter_accuracy=round(sum(x.parameter_accuracy for x in items) / len(items), 4),
            task_success_rate=round(sum(1 for x in items if x.task_success) / len(items), 4),
            card_grounding_rate=round(sum(1 for x in items if x.card_grounding_ok) / len(items), 4),
            p50_latency_ms=percentile([x.latency_ms for x in items], 50),
            p95_latency_ms=percentile([x.latency_ms for x in items], 95),
        )
        for cat, items in sorted(categories.items())
    )

    return EvalRunSummary(
        run_mode=run_mode,
        model_id=model_id,
        pass_label=pass_label,
        synthetic_tokens=synthetic_tokens,
        total_cases=total,
        failed_exceptions=sum(1 for c in cases if c.error is not None),
        tool_selection_rate=round(sum(1 for c in cases if c.tool_selection_ok) / total, 4),
        avg_parameter_accuracy=round(sum(c.parameter_accuracy for c in cases) / total, 4),
        task_success_rate=round(sum(1 for c in cases if c.task_success) / total, 4),
        card_grounding_rate=round(sum(1 for c in cases if c.card_grounding_ok) / total, 4),
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        avg_latency_ms=round(sum(latencies) / total, 2),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=total_cost,
        avg_cost_usd=round(total_cost / total, 8),
        all_pricing_known=all(c.pricing_known for c in cases),
        cache_stats=cache_stats,
        by_category=cat_summaries,
        cases=tuple(cases),
    )


def compute_cache_ablation(cold: EvalRunSummary, warm: EvalRunSummary) -> CacheAblationDelta:
    """Compute token, USD cost, and latency deltas between Cold and Warm cache passes."""
    cold_tokens = cold.total_input_tokens + cold.total_output_tokens
    warm_tokens = warm.total_input_tokens + warm.total_output_tokens
    token_red = (
        round(((cold_tokens - warm_tokens) / cold_tokens) * 100.0, 2) if cold_tokens > 0 else 0.0
    )
    cost_red = (
        round(((cold.total_cost_usd - warm.total_cost_usd) / cold.total_cost_usd) * 100.0, 2)
        if cold.total_cost_usd > 0.0
        else 0.0
    )
    return CacheAblationDelta(
        cold=cold,
        warm=warm,
        token_reduction_pct=token_red,
        cost_reduction_pct=cost_red,
        latency_delta_ms=round(cold.avg_latency_ms - warm.avg_latency_ms, 2),
    )
