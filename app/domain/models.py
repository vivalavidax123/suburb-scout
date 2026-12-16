"""Framework-agnostic domain models and enums for suburb data and scoring."""

from dataclasses import dataclass
from enum import StrEnum


class PropertyType(StrEnum):
    """Supported residential property types from Victorian rental reports."""

    ONE_BR_FLAT = "1br_flat"
    TWO_BR_FLAT = "2br_flat"
    TWO_BR_HOUSE = "2br_house"
    THREE_BR_HOUSE = "3br_house"
    ALL = "all"


class ScoringProfile(StrEnum):
    """Preset weighting profiles for suburb scoring."""

    BALANCED = "balanced"
    STUDENT = "student"
    FAMILY = "family"
    COMMUTER = "commuter"


@dataclass(frozen=True, slots=True)
class SuburbRecord:
    """Canonical Melbourne suburb record for ingestion and domain logic."""

    slug: str
    name: str
    name_normalized: str
    postcode: str
    state: str
    lga: str
    region: str
    latitude: float
    longitude: float
    population: int
    cbd_distance_km: float
    cbd_commute_mins: int
    transit_modes: tuple[str, ...]
    description: str


@dataclass(frozen=True, slots=True)
class RentalMetricRecord:
    """Quarterly median weekly rent record for a suburb and property type."""

    suburb_name_normalized: str
    property_type: PropertyType
    period: str
    median_weekly_rent: int
    sample_count: int | None = None
    annual_change_pct: float | None = None
    source: str = "dffh"


@dataclass(frozen=True, slots=True)
class CrimeMetricRecord:
    """Annual recorded crime statistics for a suburb."""

    suburb_name_normalized: str
    year: int
    total_incidents: int
    rate_per_100k: float
    violent_rate_per_100k: float | None = None
    property_rate_per_100k: float | None = None
    source: str = "csa"


@dataclass(frozen=True, slots=True)
class SuburbMetricsInput:
    """Input metrics required to compute a suburb suitability score."""

    suburb_name: str
    median_weekly_rent: int
    crime_rate_per_100k: float
    cbd_commute_mins: int
    transit_modes: tuple[str, ...]
