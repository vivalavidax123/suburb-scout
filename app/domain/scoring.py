"""Continuous multi-pillar suburb scoring engine (framework-free domain logic)."""

import math
from dataclasses import dataclass

from app.domain.models import ScoringProfile, SuburbMetricsInput

DEFAULT_TARGET_WEEKLY_RENT = 600
DEFAULT_MAX_COMMUTE_MINS = 40
_SAFETY_BASELINE_RATE = 1500.0
_SAFETY_DECAY_SCALE = 11000.0
_COMMUTE_FULL_SCORE_MINS = 15.0
_MAX_LOGISTIC_EXPONENT = 700.0  # math.exp overflows just above 709
_BUS_ONLY_COMMUTE_CAP = 78.0
_RAIL_TRANSIT_MODES = frozenset({"train", "tram"})


@dataclass(frozen=True, slots=True)
class ScoringWeights:
    """Relative weights across affordability, safety, and commute pillars."""

    affordability: float
    safety: float
    commute: float

    def normalized(self) -> "ScoringWeights":
        """Validate non-negative finite weights and normalize so they sum to 1.0."""
        values = (self.affordability, self.safety, self.commute)
        if any(not math.isfinite(v) or v < 0.0 for v in values):
            raise ValueError("Scoring weights must be finite and non-negative.")
        total = sum(values)
        if total <= 0.0:
            raise ValueError("Scoring weights must sum to a positive number.")
        return ScoringWeights(
            affordability=self.affordability / total,
            safety=self.safety / total,
            commute=self.commute / total,
        )


PRESET_WEIGHTS: dict[ScoringProfile, ScoringWeights] = {
    ScoringProfile.BALANCED: ScoringWeights(affordability=0.35, safety=0.30, commute=0.35),
    ScoringProfile.STUDENT: ScoringWeights(affordability=0.45, safety=0.20, commute=0.35),
    ScoringProfile.FAMILY: ScoringWeights(affordability=0.25, safety=0.50, commute=0.25),
    ScoringProfile.COMMUTER: ScoringWeights(affordability=0.25, safety=0.20, commute=0.55),
}


@dataclass(frozen=True, slots=True)
class SuburbScoreResult:
    """Transparent score breakdown for a single suburb."""

    overall: float
    affordability: float
    safety: float
    commute: float
    profile: str
    weights: ScoringWeights
    notes: tuple[str, ...]


def _score_affordability(median_weekly_rent: int, target_weekly_rent: int) -> float:
    """Score rent affordability on a smooth logistic curve (0-100)."""
    if median_weekly_rent <= 0:
        raise ValueError("median_weekly_rent must be positive.")
    if target_weekly_rent <= 0:
        raise ValueError("target_weekly_rent must be positive.")

    ratio = median_weekly_rent / target_weekly_rent
    # Smooth logistic decay: ~91 at 0.7x budget, ~70 at 1.0x budget, ~34 at 1.3x budget.
    exponent = min(5.0 * (ratio - 1.17), _MAX_LOGISTIC_EXPONENT)
    return 100.0 / (1.0 + math.exp(exponent))


def _score_safety(crime_rate_per_100k: float) -> float:
    """Score safety on a smooth exponential decay curve (0-100)."""
    if not math.isfinite(crime_rate_per_100k) or crime_rate_per_100k < 0.0:
        raise ValueError("crime_rate_per_100k must be finite and non-negative.")

    excess = max(0.0, crime_rate_per_100k - _SAFETY_BASELINE_RATE)
    return 100.0 * math.exp(-excess / _SAFETY_DECAY_SCALE)


def _score_commute(
    cbd_commute_mins: int,
    transit_modes: tuple[str, ...],
    max_commute_mins: int,
) -> float:
    """Score CBD public-transport commute with half-life decay and bus-only cap."""
    if cbd_commute_mins < 0:
        raise ValueError("cbd_commute_mins must be non-negative.")
    if max_commute_mins <= 0:
        raise ValueError("max_commute_mins must be positive.")

    normalized_modes = {mode.strip().lower() for mode in transit_modes}
    has_rail_or_tram = bool(normalized_modes & _RAIL_TRANSIT_MODES)

    if cbd_commute_mins <= _COMMUTE_FULL_SCORE_MINS:
        raw_score = 100.0
    else:
        half_life = max(15.0, max_commute_mins * 0.65)
        raw_score = 100.0 * (2.0 ** (-(cbd_commute_mins - _COMMUTE_FULL_SCORE_MINS) / half_life))

    if not has_rail_or_tram:
        return min(raw_score, _BUS_ONLY_COMMUTE_CAP)
    return raw_score


def score_suburb(
    metrics: SuburbMetricsInput,
    *,
    profile: ScoringProfile = ScoringProfile.BALANCED,
    custom_weights: ScoringWeights | None = None,
    target_weekly_rent: int | None = None,
    max_commute_mins: int = DEFAULT_MAX_COMMUTE_MINS,
) -> SuburbScoreResult:
    """Compute a deterministic, continuous suitability score for a suburb."""
    budget = target_weekly_rent if target_weekly_rent is not None else DEFAULT_TARGET_WEEKLY_RENT
    raw_weights = custom_weights if custom_weights is not None else PRESET_WEIGHTS[profile]
    weights = raw_weights.normalized()
    profile_label = "custom" if custom_weights is not None else profile.value

    affordability = _score_affordability(metrics.median_weekly_rent, budget)
    safety = _score_safety(metrics.crime_rate_per_100k)
    commute = _score_commute(metrics.cbd_commute_mins, metrics.transit_modes, max_commute_mins)

    overall = (
        weights.affordability * affordability + weights.safety * safety + weights.commute * commute
    )

    notes: list[str] = []
    if metrics.median_weekly_rent <= budget:
        notes.append(f"Within weekly rent target (${metrics.median_weekly_rent} <= ${budget}).")
    else:
        notes.append(f"Above weekly rent target (${metrics.median_weekly_rent} > ${budget}).")

    if metrics.cbd_commute_mins <= max_commute_mins:
        notes.append(f"Within CBD commute target ({metrics.cbd_commute_mins} min).")
    else:
        notes.append(f"Exceeds CBD commute target ({metrics.cbd_commute_mins} min).")

    normalized_modes = {mode.strip().lower() for mode in metrics.transit_modes}
    if not normalized_modes:
        notes.append("No transit modes recorded (commute score capped below rail/tram hubs).")
    elif not (normalized_modes & _RAIL_TRANSIT_MODES):
        notes.append("Bus-only transit access (commute score capped below rail/tram hubs).")

    return SuburbScoreResult(
        overall=round(overall, 1),
        affordability=round(affordability, 1),
        safety=round(safety, 1),
        commute=round(commute, 1),
        profile=profile_label,
        weights=weights,
        notes=tuple(notes),
    )
