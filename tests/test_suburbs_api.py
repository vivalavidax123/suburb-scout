"""Unit tests for protected /v1/suburbs endpoints."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import DataError, InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from app.api.suburbs import _get_suburb_repo
from app.domain.auth import ApiKeyPrincipal, generate_api_key
from app.main import create_app
from app.repositories.orm import CrimeMetricORM, RentalMetricORM, SuburbORM
from app.repositories.rate_limiter import InMemoryTokenBucketRateLimiter


class _SingleKeyStore:
    def __init__(self, principal: ApiKeyPrincipal) -> None:
        self._principal = principal

    def get_by_hash(self, key_hash: str) -> ApiKeyPrincipal | None:
        return self._principal if key_hash == self._principal.key_hash else None


class _FakeSuburbRepo:
    def __init__(self, suburbs: list[SuburbORM]) -> None:
        self._suburbs = suburbs

    def list_suburbs(
        self,
        *,
        region: str | None = None,
        max_commute_mins: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[SuburbORM], int]:
        filtered = self._suburbs
        if region is not None:
            filtered = [s for s in filtered if s.region.lower() == region.lower()]
        if max_commute_mins is not None:
            filtered = [s for s in filtered if s.cbd_commute_mins <= max_commute_mins]
        return filtered[offset : offset + limit], len(filtered)

    def get_by_slug_with_metrics(self, slug: str) -> SuburbORM | None:
        for suburb in self._suburbs:
            if suburb.slug == slug:
                return suburb
        return None


def _sample_suburb() -> SuburbORM:
    suburb = SuburbORM(
        id=1,
        slug="carlton-north",
        name="Carlton North",
        name_normalized="carlton north",
        postcode="3054",
        state="VIC",
        lga="Yarra",
        region="Inner North",
        latitude=-37.7848,
        longitude=144.9731,
        population=6177,
        cbd_distance_km=3.8,
        cbd_commute_mins=18,
        transit_modes=["tram", "bus"],
        description="Quiet heritage residential pocket.",
    )
    suburb.rental_metrics = [
        RentalMetricORM(
            id=1,
            suburb_id=1,
            property_type="1br_flat",
            period="2025-Q4",
            median_weekly_rent=490,
            sample_count=95,
            annual_change_pct=4.0,
            source="seed_dffh",
        )
    ]
    suburb.crime_metrics = [
        CrimeMetricORM(
            id=1,
            suburb_id=1,
            year=2025,
            total_incidents=275,
            rate_per_100k=4452.0,
            violent_rate_per_100k=610.3,
            property_rate_per_100k=3120.8,
            source="seed_csa",
        )
    ]
    return suburb


def test_list_and_get_suburb_detail_and_404() -> None:
    raw_key, key_prefix, key_hash = generate_api_key()
    principal = ApiKeyPrincipal(
        id=1,
        name="unit-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=10,
        rate_limit_refill_per_sec=1.0,
        is_active=True,
    )
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: _FakeSuburbRepo([_sample_suburb()])
    client = TestClient(app)
    headers = {"X-API-Key": raw_key}

    r_list = client.get("/v1/suburbs?region=Inner%20North&max_commute_mins=25", headers=headers)
    assert r_list.status_code == 200
    assert r_list.headers["X-RateLimit-Limit"] == "10"
    assert r_list.headers["X-RateLimit-Remaining"] == "9"
    body = r_list.json()
    assert body["total"] == 1
    assert body["items"][0]["slug"] == "carlton-north"

    r_detail = client.get("/v1/suburbs/carlton-north", headers=headers)
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert detail["postcode"] == "3054"
    assert detail["rental_metrics"][0]["median_weekly_rent"] == 490
    assert detail["crime_metrics"][0]["rate_per_100k"] == 4452.0

    r_missing = client.get("/v1/suburbs/non-existent", headers=headers)
    assert r_missing.status_code == 404
    assert r_missing.headers["content-type"].startswith("application/problem+json")
    assert r_missing.json()["title"] == "Not Found"


def _client_with_repo(repo: object) -> TestClient:
    raw_key, key_prefix, key_hash = generate_api_key()
    principal = ApiKeyPrincipal(
        id=1,
        name="unit-client",
        key_prefix=key_prefix,
        key_hash=key_hash,
        rate_limit_capacity=10,
        rate_limit_refill_per_sec=1.0,
        is_active=True,
    )
    app = create_app(
        api_key_store=_SingleKeyStore(principal),
        rate_limiter=InMemoryTokenBucketRateLimiter(),
    )
    app.dependency_overrides[_get_suburb_repo] = lambda: repo
    return TestClient(app, raise_server_exceptions=False, headers={"X-API-Key": raw_key})


@pytest.mark.parametrize(
    "url",
    [
        "/v1/suburbs/%00",
        "/v1/suburbs/bad%20slug",
        "/v1/suburbs/" + "a" * 101,
        "/v1/suburbs?region=%00",
        "/v1/suburbs?offset=99999999999999999999999",
        f"/v1/suburbs?offset={2**63}",
    ],
)
def test_malformed_input_returns_422_without_reaching_repository(url: str) -> None:
    # A bare object() has no repository methods, so reaching it would produce a 500.
    resp = _client_with_repo(object()).get(url)

    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/problem+json")


class _RaisingRepo:
    def __init__(self, error: SQLAlchemyError) -> None:
        self._error = error

    def list_suburbs(self, **kwargs: object) -> None:
        raise self._error

    def get_by_slug_with_metrics(self, slug: str) -> None:
        raise self._error


@pytest.mark.parametrize("url", ["/v1/suburbs", "/v1/suburbs/carlton-north"])
@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (OperationalError("q", {}, Exception("x")), 503),
        (InterfaceError("q", {}, Exception("x")), 503),
        (PoolTimeoutError("pool exhausted"), 503),
        (DataError("q", {}, Exception("x")), 500),
    ],
)
def test_only_availability_errors_become_503(
    url: str, error: SQLAlchemyError, expected_status: int
) -> None:
    resp = _client_with_repo(_RaisingRepo(error)).get(url)

    assert resp.status_code == expected_status
