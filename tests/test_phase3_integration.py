"""PostgreSQL + Redis end-to-end integration test for POST /v1/chat and all 5 SQL tools."""

import pytest
import redis
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.config import get_settings
from app.domain.agent import LLMResponse, TokenUsage, ToolCall
from app.domain.models import PropertyType
from app.main import create_app
from app.repositories.commute import BaselineCommuteProvider
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.llm_bedrock import FakeLLMClient
from app.repositories.orm import ApiKeyORM, RentalMetricORM, SuburbORM
from app.repositories.suburb_repo import SuburbRepository
from app.services.api_keys import create_api_key_record
from app.services.tools import build_suburb_tools


@pytest.mark.integration
def test_property_type_all_supports_search_score_and_compare() -> None:
    """property_type='all' returns a labelled rent and works with budget, score and compare."""
    engine = create_db_engine(get_settings().database_url)
    try:
        registry = build_suburb_tools(create_session_factory(engine), BaselineCommuteProvider())

        search = registry.execute(
            ToolCall("s", "search_suburbs", {"property_type": "all", "max_weekly_rent": 900})
        )
        assert not search.is_error
        assert search.content["count"] > 0
        for suburb in search.content["suburbs"]:
            assert suburb["property_type"] == "all"
            assert suburb["median_weekly_rent"] <= 900
            assert suburb["rent_basis"]

        score = registry.execute(
            ToolCall("c", "score_suburb", {"suburb": "Carlton", "property_type": "all"})
        )
        assert not score.is_error, score.content
        assert score.content["suburb"]["median_weekly_rent"] is not None

        compare = registry.execute(
            ToolCall(
                "m",
                "compare_suburbs",
                {"suburbs": ["Carlton", "Parkville"], "property_type": "all"},
            )
        )
        assert not compare.is_error, compare.content
        assert {s["slug"] for s in compare.content["suburbs"]} == {"carlton", "parkville"}
    finally:
        engine.dispose()


@pytest.mark.integration
def test_chat_end_to_end_executes_real_sql_tools_against_postgres() -> None:
    """POST /v1/chat runs multi-step real PostgreSQL tools with auth and Redis rate limiting."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)

    created_key_id: int | None = None
    try:
        with session_factory() as session:
            raw_key, principal = create_api_key_record(
                session,
                name="phase3-chat-integration",
                capacity=5,
                refill_per_sec=1.0,
            )
            created_key_id = principal.id

        llm = FakeLLMClient(
            [
                # Step 1: search suburbs under $500/wk within 25 mins of CBD with rail/tram
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            tool_use_id="call-search",
                            name="search_suburbs",
                            arguments={
                                "property_type": "1br_flat",
                                "max_weekly_rent": 500,
                                "max_commute_mins": 25,
                                "require_rail_or_tram": True,
                                "limit": 5,
                            },
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=250, output_tokens=40),
                    model_id="amazon.nova-micro-v1:0",
                    latency_ms=100.0,
                ),
                # Step 2: parallel compare_suburbs + commute_time + get_suburb_profile
                LLMResponse(
                    text="",
                    tool_calls=(
                        ToolCall(
                            tool_use_id="call-compare",
                            name="compare_suburbs",
                            arguments={
                                "suburbs": ["Carlton North", "Parkville"],
                                "property_type": "1br_flat",
                                "profile": "student",
                                "target_weekly_rent": 500,
                            },
                        ),
                        ToolCall(
                            tool_use_id="call-commute",
                            name="commute_time",
                            arguments={"suburb": "Carlton North"},
                        ),
                        ToolCall(
                            tool_use_id="call-profile",
                            name="get_suburb_profile",
                            arguments={"suburb": "Parkville"},
                        ),
                    ),
                    stop_reason="tool_use",
                    usage=TokenUsage(input_tokens=420, output_tokens=60),
                    model_id="amazon.nova-micro-v1:0",
                    latency_ms=130.0,
                ),
                # Step 3: final grounded answer
                LLMResponse(
                    text=(
                        "Top picks under $500/wk: Carlton North ($490/wk, 18 min CBD commute) "
                        "and Parkville ($485/wk, 15 min CBD commute)."
                    ),
                    tool_calls=(),
                    stop_reason="end_turn",
                    usage=TokenUsage(input_tokens=600, output_tokens=75),
                    model_id="amazon.nova-micro-v1:0",
                    latency_ms=150.0,
                ),
            ]
        )

        app = create_app(
            settings=settings,
            engine=engine,
            redis_client=redis_client,
            llm_client=llm,
            commute_provider=BaselineCommuteProvider(),
        )

        with TestClient(app) as client:
            resp = client.post(
                "/v1/chat",
                headers={"X-API-Key": raw_key},
                json={
                    "message": "Recommend safe suburbs under $500/wk within 25 mins of CBD",
                    "profile": "student",
                    "property_type": "1br_flat",
                },
            )

        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == "5"
        assert resp.headers["X-RateLimit-Remaining"] == "4"

        body = resp.json()
        assert body["usage"]["steps"] == 3
        assert body["usage"]["stopped_reason"] == "end_turn"
        assert [rec["slug"] for rec in body["recommendations"]] == [
            "carlton-north",
            "parkville",
        ]
        assert body["recommendations"][0]["median_weekly_rent"] == 490
        assert body["recommendations"][0]["overall_score"] is not None
        assert len(body["trace"][1]["tool_calls"]) == 3
        assert all(tc["status"] == "ok" for tc in body["trace"][1]["tool_calls"])
    finally:
        if created_key_id is not None:
            redis_client.delete(f"rl:tb:{created_key_id}")
            with session_factory() as cleanup_session:
                cleanup_session.execute(delete(ApiKeyORM).where(ApiKeyORM.id == created_key_id))
                cleanup_session.commit()
        redis_client.close()
        engine.dispose()


@pytest.mark.integration
def test_property_type_all_prefers_reported_rent_else_derives_latest_quarter() -> None:
    """'all' ignores older quarters, derives a median, and prefers a reported 'all' row."""
    engine = create_db_engine(get_settings().database_url)
    try:
        with create_session_factory(engine)() as session:
            suburb = SuburbORM(
                slug="zz-all-rent-test",
                name="Zz All Rent Test",
                name_normalized="zz all rent test",
                postcode="3999",
                state="VIC",
                lga="Test",
                region="Test",
                latitude=-37.8,
                longitude=144.9,
                population=1,
                cbd_distance_km=1.0,
                cbd_commute_mins=10,
                transit_modes=["tram"],
                description="Rolled back after the test.",
            )
            session.add(suburb)
            session.flush()

            def _add_rent(property_type: str, period: str, rent: int) -> None:
                session.add(
                    RentalMetricORM(
                        suburb_id=suburb.id,
                        property_type=property_type,
                        period=period,
                        median_weekly_rent=rent,
                        source="test",
                    )
                )
                session.flush()

            def _lookup() -> tuple[int | None, str | None, str | None]:
                row = SuburbRepository(session).find_suburb_with_latest_metrics(
                    suburb.slug, property_type=PropertyType.ALL
                )
                assert row is not None
                return row.median_weekly_rent, row.rent_period, row.rent_basis

            assert _lookup() == (None, None, None)

            _add_rent("all", "2025-Q3", 999)
            _add_rent("1br_flat", "2025-Q4", 400)
            _add_rent("2br_flat", "2025-Q4", 500)
            _add_rent("3br_house", "2025-Q4", 900)
            assert _lookup() == (500, "2025-Q4", "derived_median_of_property_type_medians")

            _add_rent("all", "2025-Q4", 555)
            assert _lookup() == (555, "2025-Q4", "reported")

            session.rollback()
    finally:
        engine.dispose()
