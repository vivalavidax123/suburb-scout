"""Unit tests for ToolRegistry validation, JSON schema export, and commute providers."""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from app.domain.agent import SuburbSearchRow, ToolCall
from app.domain.models import PropertyType
from app.repositories.commute import (
    BaselineCommuteProvider,
    PtvCommuteProvider,
    sign_ptv_request_path,
)
from app.services.tools import ToolDefinition, ToolRegistry, build_suburb_tools


class _EchoArgs(BaseModel):
    query: str = Field(min_length=2)
    limit: int = Field(default=5, ge=1, le=10)


def _sample_row() -> SuburbSearchRow:
    return SuburbSearchRow(
        slug="carlton-north",
        name="Carlton North",
        postcode="3054",
        state="VIC",
        lga="Yarra",
        region="Inner North",
        latitude=-37.7848,
        longitude=144.9731,
        population=6177,
        cbd_distance_km=3.8,
        cbd_commute_mins=18,
        transit_modes=("tram", "bus"),
        description="Quiet heritage residential pocket.",
        property_type="1br_flat",
        median_weekly_rent=490,
        rent_period="2025-Q4",
        crime_rate_per_100k=4452.0,
        crime_year=2025,
    )


def test_tool_registry_exports_json_schema_and_executes_valid_call() -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_tool",
                description="Echoes validated query",
                args_model=_EchoArgs,
                handler=lambda args: {"echo": args.query, "limit": args.limit},
            )
        ]
    )

    specs = registry.specs()
    assert len(specs) == 1
    assert specs[0].name == "echo_tool"
    assert "query" in specs[0].input_schema["properties"]

    result = registry.execute(
        ToolCall(tool_use_id="t1", name="echo_tool", arguments={"query": "carlton"})
    )
    assert not result.is_error
    assert result.content == {"echo": "carlton", "limit": 5}


def test_tool_registry_returns_error_for_unknown_tool_and_invalid_arguments() -> None:
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="echo_tool",
                description="Echoes validated query",
                args_model=_EchoArgs,
                handler=lambda args: {"echo": args.query},
            )
        ]
    )

    unknown = registry.execute(ToolCall(tool_use_id="t1", name="nope", arguments={}))
    assert unknown.is_error
    assert "Unknown tool" in unknown.content["error"]

    invalid = registry.execute(
        ToolCall(tool_use_id="t2", name="echo_tool", arguments={"query": "a", "limit": 99})
    )
    assert invalid.is_error
    assert "Invalid arguments" in invalid.content["error"]


def test_commute_time_omits_rent_and_profile_uses_requested_property_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = MagicMock()
    repo.find_suburb_with_latest_metrics.return_value = _sample_row()
    repo.get_by_slug_with_metrics.return_value = MagicMock(rental_metrics=[], crime_metrics=[])
    monkeypatch.setattr("app.services.tools.SuburbRepository", lambda _: repo)
    registry = build_suburb_tools(MagicMock(), BaselineCommuteProvider())

    commute = registry.execute(ToolCall("t1", "commute_time", {"suburb": "Carlton North"}))
    assert not commute.is_error
    assert not {"property_type", "median_weekly_rent", "rent_period"} & set(
        commute.content["suburb"]
    )

    profile = registry.execute(
        ToolCall(
            "t2",
            "get_suburb_profile",
            {"suburb": "Carlton North", "property_type": "3br_house"},
        )
    )
    assert not profile.is_error
    repo.find_suburb_with_latest_metrics.assert_called_with(
        "Carlton North", property_type=PropertyType.THREE_BR_HOUSE
    )


def test_commute_providers_and_ptv_hmac_signature() -> None:
    row = _sample_row()

    baseline = BaselineCommuteProvider().get_cbd_commute(row)
    assert baseline.cbd_commute_mins == 18
    assert baseline.source == "baseline_db"

    # Without PTV credentials, PtvCommuteProvider cleanly falls back to baseline_db.
    ptv_unconfigured = PtvCommuteProvider(dev_id=None, api_key=None).get_cbd_commute(row)
    assert ptv_unconfigured.source == "baseline_db"
    assert ptv_unconfigured.cbd_commute_mins == 18

    signed = sign_ptv_request_path("/v3/routes", dev_id="1000001", api_key="secret-key")
    assert signed.startswith(
        "https://timetableapi.ptv.vic.gov.au/v3/routes?devid=1000001&signature="
    )
    signature = signed.rsplit("signature=", 1)[1]
    assert len(signature) == 40
    assert signature == signature.upper()


@pytest.mark.parametrize("scorable", [(), ("Carlton North",)])
def test_compare_suburbs_reports_existing_suburbs_with_missing_metrics(
    monkeypatch: pytest.MonkeyPatch, scorable: tuple[str, ...]
) -> None:
    def _find(name: str, **_: object) -> SuburbSearchRow | None:
        if name == "Atlantis":
            return None
        rent = 490 if name in scorable else None
        return replace(_sample_row(), name=name, median_weekly_rent=rent)

    repo = MagicMock()
    repo.find_suburb_with_latest_metrics.side_effect = _find
    monkeypatch.setattr("app.services.tools.SuburbRepository", lambda _: repo)
    registry = build_suburb_tools(MagicMock(), BaselineCommuteProvider())
    names = ["Carlton North", "Parkville", "Atlantis"]

    result = registry.execute(ToolCall("t1", "compare_suburbs", {"suburbs": names}))

    expected_missing = [n for n in names[:2] if n not in scorable]
    assert result.content["missing_metrics"] == expected_missing
    assert result.content["not_found"] == ["Atlantis"]
    assert result.is_error is (not scorable)
    if scorable:
        assert [s["name"] for s in result.content["suburbs"]] == list(scorable)
    else:
        error = result.content["error"]
        assert "missing rent or crime metrics: ['Carlton North', 'Parkville']" in error
        assert "not found: ['Atlantis']" in error
