"""JSON and Markdown report renderers for Suburb Scout evaluation runs."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from eval.metrics import CacheAblationDelta, EvalRunSummary


def _pct(ratio: float) -> str:
    return f"{ratio * 100.0:.1f}%"


def render_json_report(
    *,
    runs: Sequence[EvalRunSummary],
    cache_ablations: Sequence[CacheAblationDelta] = (),
) -> str:
    """Serialize evaluation summaries and ablations to indented JSON."""
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "runs": [asdict(run) for run in runs],
        "cache_ablations": [
            {
                "model_id": ab.cold.model_id,
                "run_mode": ab.cold.run_mode,
                "token_reduction_pct": ab.token_reduction_pct,
                "cost_reduction_pct": ab.cost_reduction_pct,
                "latency_delta_ms": ab.latency_delta_ms,
            }
            for ab in cache_ablations
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def render_markdown_report(
    *,
    runs: Sequence[EvalRunSummary],
    cache_ablations: Sequence[CacheAblationDelta] = (),
) -> str:
    """Render a clean GitHub-Flavored Markdown benchmark report with explicit mode labeling."""
    lines: list[str] = [
        "# Suburb Scout Evaluation Report",
        "",
        f"- **Generated (UTC)**: `{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
    ]
    if runs:
        first = runs[0]
        mode_note = (
            " (`synthetic` scripted tool-calling validation — NOT live LLM accuracy)"
            if first.synthetic_tokens
            else " (live Amazon Bedrock inference)"
        )
        lines.append(f"- **Run Mode**: `{first.run_mode}`{mode_note}")
        lines.append(f"- **Cases per Pass**: `{first.total_cases}`")
    lines.append("")

    # Headline summary / multi-model comparison table
    lines.extend(
        [
            "## Summary",
            "",
            (
                "| Model | Pass | Tool Selection | Param Accuracy | Task Success "
                "| Card Grounding | p50 (ms) | p95 (ms) | Total Tokens "
                "| Est. Cost (USD) | Pricing Known |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in runs:
        total_tokens = run.total_input_tokens + run.total_output_tokens
        lines.append(
            f"| `{run.model_id}` | {run.pass_label} | {_pct(run.tool_selection_rate)} | "
            f"{_pct(run.avg_parameter_accuracy)} | {_pct(run.task_success_rate)} | "
            f"{_pct(run.card_grounding_rate)} | {run.p50_latency_ms:.2f} | "
            f"{run.p95_latency_ms:.2f} | {total_tokens:,} | "
            f"${run.total_cost_usd:.6f} | {run.all_pricing_known} |"
        )
    lines.append("")

    # Cache ablation table
    if cache_ablations:
        lines.extend(
            [
                "## Cache Ablation (Cold vs Warm)",
                "",
                (
                    "| Model | Cold Tokens | Warm Tokens | Token Reduction "
                    "| Cold Cost (USD) | Warm Cost (USD) | Cost Reduction "
                    "| Warm LLM Cache Hits |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ab in cache_ablations:
            cold_tok = ab.cold.total_input_tokens + ab.cold.total_output_tokens
            warm_tok = ab.warm.total_input_tokens + ab.warm.total_output_tokens
            warm_hits = ab.warm.cache_stats.llm_hits if ab.warm.cache_stats else 0
            lines.append(
                f"| `{ab.cold.model_id}` | {cold_tok:,} | {warm_tok:,} | "
                f"{ab.token_reduction_pct:.1f}% | ${ab.cold.total_cost_usd:.6f} | "
                f"${ab.warm.total_cost_usd:.6f} | {ab.cost_reduction_pct:.1f}% | {warm_hits} |"
            )
        lines.append("")

    # Per-category breakdown for primary (first) pass
    if runs and runs[0].by_category:
        primary = runs[0]
        lines.extend(
            [
                f"## Category Breakdown (`{primary.model_id}` — {primary.pass_label})",
                "",
                (
                    "| Category | Cases | Tool Selection | Param Accuracy "
                    "| Task Success | Card Grounding | p50 (ms) | p95 (ms) |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cat in primary.by_category:
            lines.append(
                f"| `{cat.category}` | {cat.total_cases} | {_pct(cat.tool_selection_rate)} | "
                f"{_pct(cat.avg_parameter_accuracy)} | {_pct(cat.task_success_rate)} | "
                f"{_pct(cat.card_grounding_rate)} | {cat.p50_latency_ms:.2f} | "
                f"{cat.p95_latency_ms:.2f} |"
            )
        lines.append("")

    # Failure details (if any)
    failures = [
        (run.model_id, run.pass_label, case)
        for run in runs
        for case in run.cases
        if not (case.tool_selection_ok and case.task_success and case.card_grounding_ok)
        or case.error is not None
    ]
    if failures:
        lines.extend(["## Failed Cases", ""])
        for model_id, pass_label, case in failures:
            detail = case.error if case.error else "; ".join(case.failure_notes)
            lines.append(f"- `{case.case_id}` (`{model_id}` / {pass_label}): {detail}")
        lines.append("")

    return "\n".join(lines)
