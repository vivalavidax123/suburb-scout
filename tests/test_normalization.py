"""Unit tests for Victorian suburb normalization and tabular parsing helpers."""

import pytest

from app.domain.models import PropertyType
from app.domain.normalization import (
    normalize_property_type,
    normalize_suburb_name,
    parse_optional_float,
    parse_optional_int,
    slugify_suburb,
    split_dffh_suburb_group,
)


def test_normalize_suburb_name_strips_whitespace_and_state_suffix() -> None:
    assert normalize_suburb_name("  Carlton   North ") == "carlton north"
    assert normalize_suburb_name("Carlton, VIC 3053") == "carlton"
    assert normalize_suburb_name("Box Hill VIC") == "box hill"


def test_slugify_suburb_produces_kebab_case() -> None:
    assert slugify_suburb("Carlton North") == "carlton-north"
    assert slugify_suburb("St Kilda, VIC 3182") == "st-kilda"


def test_slugify_suburb_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="Cannot build suburb slug"):
        slugify_suburb("   ")


def test_split_dffh_suburb_group_splits_combined_labels() -> None:
    assert split_dffh_suburb_group("Carlton-Parkville") == ["Carlton", "Parkville"]
    assert split_dffh_suburb_group("East Melbourne / Jolimont") == ["East Melbourne", "Jolimont"]
    assert split_dffh_suburb_group("   ") == []


def test_parse_optional_int_and_float_handle_suppressed_and_formatted_values() -> None:
    assert parse_optional_int("-") is None
    assert parse_optional_int("N/A") is None
    assert parse_optional_int("*") is None
    assert parse_optional_int("$550") == 550
    assert parse_optional_int("1,250") == 1250
    assert parse_optional_float("4.8%") == pytest.approx(4.8)
    assert parse_optional_float(None) is None


def test_parse_optional_numeric_rejects_malformed_or_boolean_values() -> None:
    with pytest.raises(ValueError):
        parse_optional_int("not-a-number")
    with pytest.raises(ValueError):
        parse_optional_int("12.5")
    with pytest.raises(ValueError):
        parse_optional_float(True)


def test_normalize_property_type_maps_dffh_aliases() -> None:
    assert normalize_property_type("1 Bedroom Flat") == PropertyType.ONE_BR_FLAT
    assert normalize_property_type("2 bedroom flats") == PropertyType.TWO_BR_FLAT
    assert normalize_property_type("3 Bedroom House") == PropertyType.THREE_BR_HOUSE
    assert normalize_property_type("all properties") == PropertyType.ALL
    assert normalize_property_type("commercial warehouse") is None
