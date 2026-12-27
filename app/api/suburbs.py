"""Protected read-only suburb endpoints backed by Phase 1 PostgreSQL data."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query
from pydantic import BaseModel

from app.api.dependencies import DB_UNAVAILABLE_ERRORS, AuthenticatedClient, DbSession
from app.domain.errors import NotFoundError, ServiceUnavailableError
from app.repositories.orm import SuburbORM
from app.repositories.suburb_repo import SuburbRepository

router = APIRouter(prefix="/v1/suburbs", tags=["suburbs"])

# Reject input PostgreSQL cannot accept, so it fails as a 422 instead of a database error.
_SLUG_PATTERN = r"^[A-Za-z0-9-]+$"
_NO_CONTROL_CHARS_PATTERN = r"^[^\x00-\x1f\x7f]*$"
_MAX_OFFSET = 2**63 - 1  # PostgreSQL bigint


class SuburbSummary(BaseModel):
    """Summary representation of a Melbourne suburb."""

    slug: str
    name: str
    postcode: str
    state: str
    lga: str
    region: str
    population: int
    cbd_distance_km: float
    cbd_commute_mins: int
    transit_modes: list[str]


class SuburbListResponse(BaseModel):
    """Paginated list of suburbs."""

    items: list[SuburbSummary]
    total: int
    limit: int
    offset: int


class RentalMetricResponse(BaseModel):
    """Quarterly median weekly rent record."""

    property_type: str
    period: str
    median_weekly_rent: int
    sample_count: int | None
    annual_change_pct: float | None
    source: str


class CrimeMetricResponse(BaseModel):
    """Annual crime statistics record."""

    year: int
    total_incidents: int
    rate_per_100k: float
    violent_rate_per_100k: float | None
    property_rate_per_100k: float | None
    source: str


class SuburbDetailResponse(SuburbSummary):
    """Detailed suburb profile including description, rents, and crime statistics."""

    latitude: float
    longitude: float
    description: str
    rental_metrics: list[RentalMetricResponse]
    crime_metrics: list[CrimeMetricResponse]


def _get_suburb_repo(session: DbSession) -> SuburbRepository:
    return SuburbRepository(session)


SuburbRepoDep = Annotated[SuburbRepository, Depends(_get_suburb_repo)]


def _to_summary(row: SuburbORM) -> SuburbSummary:
    return SuburbSummary(
        slug=row.slug,
        name=row.name,
        postcode=row.postcode,
        state=row.state,
        lga=row.lga,
        region=row.region,
        population=row.population,
        cbd_distance_km=row.cbd_distance_km,
        cbd_commute_mins=row.cbd_commute_mins,
        transit_modes=list(row.transit_modes),
    )


@router.get("", response_model=SuburbListResponse)
def list_suburbs(
    _client: AuthenticatedClient,
    repo: SuburbRepoDep,
    region: Annotated[str | None, Query(max_length=50, pattern=_NO_CONTROL_CHARS_PATTERN)] = None,
    max_commute_mins: Annotated[int | None, Query(ge=0, le=180)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=_MAX_OFFSET)] = 0,
) -> SuburbListResponse:
    """List Melbourne suburbs with optional region and CBD commute filters."""
    try:
        rows, total = repo.list_suburbs(
            region=region,
            max_commute_mins=max_commute_mins,
            limit=limit,
            offset=offset,
        )
    except DB_UNAVAILABLE_ERRORS as exc:
        raise ServiceUnavailableError("Suburb database is temporarily unavailable.") from exc

    return SuburbListResponse(
        items=[_to_summary(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{slug}", response_model=SuburbDetailResponse)
def get_suburb_detail(
    slug: Annotated[str, Path(max_length=100, pattern=_SLUG_PATTERN)],
    _client: AuthenticatedClient,
    repo: SuburbRepoDep,
) -> SuburbDetailResponse:
    """Return a single suburb profile with its rental and crime metrics."""
    try:
        row = repo.get_by_slug_with_metrics(slug)
    except DB_UNAVAILABLE_ERRORS as exc:
        raise ServiceUnavailableError("Suburb database is temporarily unavailable.") from exc

    if row is None:
        raise NotFoundError(f"Suburb '{slug}' not found.")

    sorted_rents = sorted(
        row.rental_metrics,
        key=lambda r: (r.period, r.property_type),
    )
    sorted_crimes = sorted(
        row.crime_metrics,
        key=lambda c: c.year,
        reverse=True,
    )

    return SuburbDetailResponse(
        slug=row.slug,
        name=row.name,
        postcode=row.postcode,
        state=row.state,
        lga=row.lga,
        region=row.region,
        population=row.population,
        cbd_distance_km=row.cbd_distance_km,
        cbd_commute_mins=row.cbd_commute_mins,
        transit_modes=list(row.transit_modes),
        latitude=row.latitude,
        longitude=row.longitude,
        description=row.description,
        rental_metrics=[
            RentalMetricResponse(
                property_type=metric.property_type,
                period=metric.period,
                median_weekly_rent=metric.median_weekly_rent,
                sample_count=metric.sample_count,
                annual_change_pct=metric.annual_change_pct,
                source=metric.source,
            )
            for metric in sorted_rents
        ],
        crime_metrics=[
            CrimeMetricResponse(
                year=metric.year,
                total_incidents=metric.total_incidents,
                rate_per_100k=metric.rate_per_100k,
                violent_rate_per_100k=metric.violent_rate_per_100k,
                property_rate_per_100k=metric.property_rate_per_100k,
                source=metric.source,
            )
            for metric in sorted_crimes
        ],
    )
