"""Unit tests for the continuous multi-pillar suburb scoring engine."""

import pytest

from app.domain.models import ScoringProfile, SuburbMetricsInput
from app.domain.scoring import ScoringWeights, score_suburb


def _make_metrics(
    *,
    rent: int = 520,
    crime_rate: float = 4800.0,
    commute_mins: int = 20,
    transit_modes: tuple[str, ...] = ("train", "tram", "bus"),
) -> SuburbMetricsInput:
    return SuburbMetricsInput(
        suburb_name="Carlton North",
        median_weekly_rent=rent,
        crime_rate_per_100k=crime_rate,
        cbd_commute_mins=commute_mins,
        transit_modes=transit_modes,
    )


def test_affordability_is_monotonically_decreasing_and_continuous() -> None:
    cheaper = score_suburb(_make_metrics(rent=450), target_weekly_rent=550)
    at_budget = score_suburb(_make_metrics(rent=550), target_weekly_rent=550)
    one_dollar_over = score_suburb(_make_metrics(rent=551), target_weekly_rent=550)
    expensive = score_suburb(_make_metrics(rent=750), target_weekly_rent=550)

    assert cheaper.affordability > at_budget.affordability > expensive.affordability
    # No cliff jump across the target rent boundary.
    assert abs(at_budget.affordability - one_dollar_over.affordability) < 1.0


def test_safety_improves_as_crime_rate_decreases() -> None:
    safer = score_suburb(_make_metrics(crime_rate=3000.0))
    moderate = score_suburb(_make_metrics(crime_rate=7000.0))
    higher_crime = score_suburb(_make_metrics(crime_rate=15000.0))

    assert safer.safety > moderate.safety > higher_crime.safety


def test_commute_score_and_bus_only_cap() -> None:
    fast_rail = score_suburb(_make_metrics(commute_mins=12, transit_modes=("train", "bus")))
    fast_bus_only = score_suburb(_make_metrics(commute_mins=12, transit_modes=("bus",)))
    slow_rail = score_suburb(_make_metrics(commute_mins=45, transit_modes=("train", "bus")))

    assert fast_rail.commute == 100.0
    assert fast_bus_only.commute < fast_rail.commute
    assert fast_bus_only.commute <= 78.0
    assert fast_rail.commute > slow_rail.commute
    assert any("Bus-only" in note for note in fast_bus_only.notes)


def test_preset_profiles_reflect_user_priorities() -> None:
    # Affordable & quick commute, but higher crime -> student should outscore family.
    student_friendly = _make_metrics(rent=420, crime_rate=11000.0, commute_mins=18)
    student_score = score_suburb(
        student_friendly, profile=ScoringProfile.STUDENT, target_weekly_rent=550
    )
    family_score = score_suburb(
        student_friendly, profile=ScoringProfile.FAMILY, target_weekly_rent=550
    )
    assert student_score.overall > family_score.overall
    assert student_score.profile == "student"
    assert family_score.profile == "family"


def test_custom_weights_normalize_and_reject_invalid_values() -> None:
    result = score_suburb(
        _make_metrics(),
        custom_weights=ScoringWeights(affordability=2.0, safety=1.0, commute=1.0),
    )
    assert result.profile == "custom"
    assert result.weights.affordability == pytest.approx(0.5)
    assert result.weights.safety == pytest.approx(0.25)
    assert result.weights.commute == pytest.approx(0.25)

    with pytest.raises(ValueError, match="non-negative"):
        ScoringWeights(affordability=-0.1, safety=0.5, commute=0.6).normalized()
    with pytest.raises(ValueError, match="positive"):
        ScoringWeights(affordability=0.0, safety=0.0, commute=0.0).normalized()


def test_extreme_rent_to_budget_ratio_does_not_overflow() -> None:
    result = score_suburb(_make_metrics(rent=500), target_weekly_rent=1)
    assert result.affordability == 0.0


def test_empty_transit_modes_are_not_reported_as_bus_only() -> None:
    result = score_suburb(_make_metrics(transit_modes=()))
    assert any("No transit modes" in note for note in result.notes)
    assert not any("Bus-only" in note for note in result.notes)


def test_score_suburb_handles_extreme_rent_budget_ratio_without_overflow() -> None:
    result = score_suburb(_make_metrics(rent=500), target_weekly_rent=1)

    assert 0.0 <= result.affordability <= 100.0
    assert 0.0 <= result.overall <= 100.0


def test_score_suburb_rejects_invalid_metrics() -> None:
    with pytest.raises(ValueError, match="median_weekly_rent"):
        score_suburb(_make_metrics(rent=0))
    with pytest.raises(ValueError, match="crime_rate_per_100k"):
        score_suburb(_make_metrics(crime_rate=-10.0))
    with pytest.raises(ValueError, match="cbd_commute_mins"):
        score_suburb(_make_metrics(commute_mins=-5))
