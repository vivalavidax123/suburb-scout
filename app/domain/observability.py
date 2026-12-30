"""Framework-free domain contracts for LLM cost estimation and metrics emission."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """On-demand token pricing in USD per 1,000,000 tokens."""

    input_usd_per_1m: float
    output_usd_per_1m: float


# AWS Bedrock Sydney (ap-southeast-2) standard on-demand Converse pricing in USD / 1M tokens.
# Source: https://aws.amazon.com/bedrock/pricing/ (checked 2026-12-30).
# Note: Represents a lower-bound estimate for completed Converse calls only (timed-out calls
# report 0 tokens, mid-run failures discard partial steps, and embeddings are not metered here).
MODEL_PRICING_USD_PER_1M: dict[str, ModelPricing] = {
    "amazon.nova-micro-v1:0": ModelPricing(input_usd_per_1m=0.037, output_usd_per_1m=0.148),
    "amazon.nova-lite-v1:0": ModelPricing(input_usd_per_1m=0.063, output_usd_per_1m=0.252),
    "amazon.nova-pro-v1:0": ModelPricing(input_usd_per_1m=0.84, output_usd_per_1m=3.36),
    "anthropic.claude-3-5-haiku-20241022-v1:0": ModelPricing(
        input_usd_per_1m=1.00,
        output_usd_per_1m=5.00,
    ),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": ModelPricing(
        input_usd_per_1m=3.00,
        output_usd_per_1m=15.00,
    ),
}

_CROSS_REGION_PREFIXES = ("au.", "apac.", "us.", "eu.", "global.")


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Estimated USD cost for a Bedrock Converse call."""

    cost_usd: float
    pricing_known: bool


def _resolve_pricing(model_id: str) -> ModelPricing | None:
    normalized = model_id.strip().lower()
    if normalized in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[normalized]
    for prefix in _CROSS_REGION_PREFIXES:
        if normalized.startswith(prefix):
            stripped = normalized.removeprefix(prefix)
            if stripped in MODEL_PRICING_USD_PER_1M:
                return MODEL_PRICING_USD_PER_1M[stripped]
    return None


def estimate_llm_cost(model_id: str, input_tokens: int, output_tokens: int) -> CostEstimate:
    """Estimate USD cost for a Converse call using the Sydney on-demand pricing table."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    pricing = _resolve_pricing(model_id)
    if pricing is None:
        return CostEstimate(cost_usd=0.0, pricing_known=False)

    raw_cost = (
        input_tokens * pricing.input_usd_per_1m + output_tokens * pricing.output_usd_per_1m
    ) / 1_000_000.0
    return CostEstimate(cost_usd=round(raw_cost, 8), pricing_known=True)


class MetricUnit(StrEnum):
    """Subset of CloudWatch EMF standard units used by Suburb Scout."""

    COUNT = "Count"
    MILLISECONDS = "Milliseconds"
    NONE = "None"


@dataclass(frozen=True, slots=True)
class MetricDatum:
    """Single numeric metric measurement for EMF emission."""

    name: str
    value: int | float
    unit: MetricUnit = MetricUnit.COUNT


class MetricsEmitter(Protocol):
    """Port interface for emitting low-cardinality operational metrics."""

    def emit(
        self,
        *,
        operation: str,
        metrics: Sequence[MetricDatum],
        properties: Mapping[str, Any] | None = None,
    ) -> None:
        """Emit one metric event scoped to a low-cardinality operation name."""
        ...
