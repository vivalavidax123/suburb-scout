"""Pure normalization helpers for Victorian suburb names and tabular data."""

import math
import re

from app.domain.models import PropertyType

_SUPPRESSED_MARKERS = frozenset(
    {"", "-", "--", "n/a", "na", "null", "none", "*", "..", "np", "≤ 3", "≤3", "<= 3", "<=3"}
)
_STATE_POSTCODE_SUFFIX_RE = re.compile(r"(?:,\s*|\s+)vic(?:\s+\d{4})?$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_GROUP_SPLIT_RE = re.compile(r"\s*[-/]\s*")

_PROPERTY_TYPE_ALIASES: dict[str, PropertyType] = {
    "1br_flat": PropertyType.ONE_BR_FLAT,
    "1 bedroom flat": PropertyType.ONE_BR_FLAT,
    "1 bedroom flats": PropertyType.ONE_BR_FLAT,
    "1 bed flat": PropertyType.ONE_BR_FLAT,
    "1br flat": PropertyType.ONE_BR_FLAT,
    "2br_flat": PropertyType.TWO_BR_FLAT,
    "2 bedroom flat": PropertyType.TWO_BR_FLAT,
    "2 bedroom flats": PropertyType.TWO_BR_FLAT,
    "2 bed flat": PropertyType.TWO_BR_FLAT,
    "2br flat": PropertyType.TWO_BR_FLAT,
    "2br_house": PropertyType.TWO_BR_HOUSE,
    "2 bedroom house": PropertyType.TWO_BR_HOUSE,
    "2 bedroom houses": PropertyType.TWO_BR_HOUSE,
    "2 bed house": PropertyType.TWO_BR_HOUSE,
    "2br house": PropertyType.TWO_BR_HOUSE,
    "3br_house": PropertyType.THREE_BR_HOUSE,
    "3 bedroom house": PropertyType.THREE_BR_HOUSE,
    "3 bedroom houses": PropertyType.THREE_BR_HOUSE,
    "3 bed house": PropertyType.THREE_BR_HOUSE,
    "3br house": PropertyType.THREE_BR_HOUSE,
    "all": PropertyType.ALL,
    "all properties": PropertyType.ALL,
}


def normalize_suburb_name(raw: str) -> str:
    """Normalize a suburb label to trimmed lowercase without state/postcode suffixes."""
    cleaned = _WHITESPACE_RE.sub(" ", raw.strip())
    cleaned = _STATE_POSTCODE_SUFFIX_RE.sub("", cleaned).strip(" ,")
    return cleaned.lower()


def slugify_suburb(raw: str) -> str:
    """Convert a suburb name into a stable lowercase kebab-case slug."""
    normalized = normalize_suburb_name(raw)
    slug = _NON_ALNUM_RE.sub("-", normalized).strip("-")
    if not slug:
        raise ValueError(f"Cannot build suburb slug from empty value: {raw!r}")
    return slug


def split_dffh_suburb_group(raw: str) -> list[str]:
    """Split DFFH grouped suburb labels (e.g. 'Carlton-Parkville') into individual names."""
    cleaned = _WHITESPACE_RE.sub(" ", raw.strip())
    if not cleaned:
        return []
    parts = [part.strip() for part in _GROUP_SPLIT_RE.split(cleaned)]
    return [part for part in parts if part]


def parse_optional_float(raw: object) -> float | None:
    """Parse an optional numeric cell, returning None for suppressed or blank markers."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Boolean value is not a valid number: {raw!r}")
    if isinstance(raw, int | float):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite numeric value: {raw!r}")
        return value

    text = str(raw).strip()
    if text.lower() in _SUPPRESSED_MARKERS:
        return None

    stripped = text.replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid numeric value: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {raw!r}")
    return value


def parse_optional_int(raw: object) -> int | None:
    """Parse an optional integer cell, returning None for suppressed or blank markers."""
    parsed = parse_optional_float(raw)
    if parsed is None:
        return None
    if not parsed.is_integer():
        raise ValueError(f"Expected integer value, got {raw!r}")
    return int(parsed)


def normalize_property_type(raw: str) -> PropertyType | None:
    """Map a DFFH sheet title or property-type string to a canonical PropertyType."""
    key = _WHITESPACE_RE.sub(" ", raw.strip().lower())
    return _PROPERTY_TYPE_ALIASES.get(key)
