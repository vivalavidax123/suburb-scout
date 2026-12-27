"""PostgreSQL + Redis integration tests for Phase 2 auth, rate limiting, and APIs."""

from uuid import uuid4

import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.config import get_settings
from app.main import create_app
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.orm import ApiKeyORM, SuburbORM
from app.services.api_keys import create_api_key_record


@pytest.mark.integration
def test_ready_auth_redis_lua_ratelimit_and_suburbs_end_to_end() -> None:
    """Exercise /ready, hashed API key auth, real Redis Lua 429, and /v1/suburbs."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    created_key_ids: list[int] = []
    try:
        with session_factory() as session:
            # Key with burst capacity=2 and slow refill so the 3rd request deterministically 429s.
            raw_key, principal = create_api_key_record(
                session,
                name="phase2-integration-test",
                capacity=2,
                refill_per_sec=0.1,
            )
            created_key_ids.append(principal.id)

            # Second key with generous capacity for detail/404 checks.
            detail_key, detail_principal = create_api_key_record(
                session,
                name="phase2-integration-detail",
                capacity=10,
                refill_per_sec=1.0,
            )
            created_key_ids.append(detail_principal.id)

        app = create_app(settings=settings, engine=engine, redis_client=redis_client)
        with TestClient(app) as client:
            # 1. /ready confirms both real Postgres and real Redis are reachable.
            ready_resp = client.get("/ready")
            assert ready_resp.status_code == 200
            assert ready_resp.json() == {
                "status": "ready",
                "checks": {"postgres": "ok", "redis": "ok"},
            }

            # 2. Missing key -> RFC 9457 401.
            unauth_resp = client.get("/v1/suburbs")
            assert unauth_resp.status_code == 401
            assert unauth_resp.headers["content-type"].startswith("application/problem+json")

            # 3. Real Redis Lua token bucket: 2 allowed, 3rd returns 429 + Retry-After.
            headers = {"X-API-Key": raw_key}
            r1 = client.get("/v1/suburbs?limit=3", headers=headers)
            assert r1.status_code == 200
            assert r1.headers["X-RateLimit-Limit"] == "2"
            assert r1.headers["X-RateLimit-Remaining"] == "1"
            assert len(r1.json()["items"]) == 3

            r2 = client.get("/v1/suburbs?limit=3", headers=headers)
            assert r2.status_code == 200
            assert r2.headers["X-RateLimit-Remaining"] == "0"

            r3 = client.get("/v1/suburbs?limit=3", headers=headers)
            assert r3.status_code == 429
            assert r3.headers["content-type"].startswith("application/problem+json")
            assert int(r3.headers["Retry-After"]) >= 1
            assert r3.headers["X-RateLimit-Remaining"] == "0"
            assert r3.json()["request_id"] == r3.headers["X-Request-ID"]

            # 4. Detail lookup + RFC 9457 404.
            detail_headers = {"X-API-Key": detail_key}
            detail_resp = client.get("/v1/suburbs/carlton-north", headers=detail_headers)
            assert detail_resp.status_code == 200
            detail_body = detail_resp.json()
            assert detail_body["name"] == "Carlton North"
            assert len(detail_body["rental_metrics"]) >= 1
            assert len(detail_body["crime_metrics"]) >= 1

            missing_resp = client.get("/v1/suburbs/does-not-exist", headers=detail_headers)
            assert missing_resp.status_code == 404
            assert missing_resp.headers["content-type"].startswith("application/problem+json")
    finally:
        if created_key_ids:
            for key_id in created_key_ids:
                redis_client.delete(f"rl:tb:{key_id}")
            with session_factory() as cleanup_session:
                cleanup_session.execute(delete(ApiKeyORM).where(ApiKeyORM.id.in_(created_key_ids)))
                cleanup_session.commit()
        redis_client.close()
        engine.dispose()


@pytest.mark.integration
def test_suburb_sql_filters_pagination_and_malformed_input() -> None:
    """Exercise the real list_suburbs() SQL against rows owned by this test."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    token = uuid4().hex[:8]
    region = f"Test Region {token}"
    slugs = [f"zz-test-{token}-{letter}" for letter in "abc"]
    key_id: int | None = None
    try:
        with session_factory() as session:
            session.add_all(
                SuburbORM(
                    slug=slug,
                    name=slug,
                    name_normalized=slug,
                    postcode="3000",
                    state="VIC",
                    lga="Test",
                    region=region,
                    latitude=-37.8,
                    longitude=144.9,
                    population=1,
                    cbd_distance_km=1.0,
                    cbd_commute_mins=commute,
                    transit_modes=[],
                    description="integration test row",
                )
                for slug, commute in zip(slugs, (10, 20, 30), strict=True)
            )
            session.commit()
            raw_key, principal = create_api_key_record(
                session, name="phase2-integration-filters", capacity=20, refill_per_sec=1.0
            )
            key_id = principal.id

        app = create_app(settings=settings, engine=engine, redis_client=redis_client)
        with TestClient(app, headers={"X-API-Key": raw_key}) as client:

            def _list(**params: str | int) -> tuple[list[str], int]:
                resp = client.get("/v1/suburbs", params=params)
                assert resp.status_code == 200
                body = resp.json()
                return [item["slug"] for item in body["items"]], body["total"]

            assert _list(region=region.upper()) == (slugs, 3)
            assert _list(region=region, max_commute_mins=20) == (slugs[:2], 2)
            assert _list(region=region, limit=1, offset=1) == (slugs[1:2], 3)
            assert _list(region=region, offset=3) == ([], 3)
            _, commute_total = _list(max_commute_mins=10, limit=100)
            _, unfiltered_total = _list()
            assert 1 <= commute_total < unfiltered_total

            assert _list(offset=2**63 - 1)[0] == []
            for url in ("/v1/suburbs/%00", "/v1/suburbs?region=%00", f"/v1/suburbs?offset={2**63}"):
                assert client.get(url).status_code == 422
    finally:
        with session_factory() as cleanup_session:
            cleanup_session.execute(delete(SuburbORM).where(SuburbORM.slug.in_(slugs)))
            if key_id is not None:
                cleanup_session.execute(delete(ApiKeyORM).where(ApiKeyORM.id == key_id))
                redis_client.delete(f"rl:tb:{key_id}")
            cleanup_session.commit()
        redis_client.close()
        engine.dispose()
