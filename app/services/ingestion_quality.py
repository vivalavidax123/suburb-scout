"""Data quality validation gate executed before persisting ingested records."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.domain.models import CrimeMetricRecord, RentalMetricRecord, SuburbRecord

_VIC_POSTCODE_RE = re.compile(r"^3\d{3}$")
_MIN_RENT_AUD = 100
_MAX_RENT_AUD = 5000
_VIC_LAT_MIN = -39.5
_VIC_LAT_MAX = -33.5
_VIC_LON_MIN = 140.5
_VIC_LON_MAX = 150.5


@dataclass(frozen=True, slots=True)
class DataQualityReport:
    """Validation outcome separating fatal errors from non-fatal warnings."""

    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Return True when no fatal data-quality errors were detected."""
        return len(self.errors) == 0


def validate_ingestion_batch(
    suburbs: Sequence[SuburbRecord],
    rents: Sequence[RentalMetricRecord],
    crimes: Sequence[CrimeMetricRecord],
) -> DataQualityReport:
    """Validate suburb, rental, and crime batches prior to database upsert."""
    errors: list[str] = []
    warnings: list[str] = []

    if not suburbs:
        errors.append("Suburb batch is empty; at least one suburb record is required.")
        return DataQualityReport(errors=tuple(errors), warnings=tuple(warnings))

    known_suburbs: set[str] = set()
    for suburb in suburbs:
        if suburb.name_normalized in known_suburbs:
            errors.append(f"Duplicate suburb name_normalized: {suburb.name_normalized!r}")
        known_suburbs.add(suburb.name_normalized)

        if not _VIC_POSTCODE_RE.match(suburb.postcode):
            errors.append(
                f"Invalid Victorian postcode for {suburb.name!r}: {suburb.postcode!r} "
                "(expected 4 digits starting with '3')."
            )
        if suburb.population <= 0:
            errors.append(f"Non-positive population for {suburb.name!r}: {suburb.population}")
        if suburb.cbd_distance_km < 0:
            errors.append(f"Negative CBD distance for {suburb.name!r}: {suburb.cbd_distance_km}")
        if suburb.cbd_commute_mins < 0:
            errors.append(
                f"Negative CBD commute minutes for {suburb.name!r}: {suburb.cbd_commute_mins}"
            )
        if not (_VIC_LAT_MIN <= suburb.latitude <= _VIC_LAT_MAX):
            errors.append(f"Latitude out of Victoria bounds for {suburb.name!r}: {suburb.latitude}")
        if not (_VIC_LON_MIN <= suburb.longitude <= _VIC_LON_MAX):
            errors.append(
                f"Longitude out of Victoria bounds for {suburb.name!r}: {suburb.longitude}"
            )

    suburbs_with_rents: set[str] = set()
    rent_keys: set[tuple[str, str, str]] = set()
    for rent in rents:
        rent_key = (rent.suburb_name_normalized, rent.property_type.value, rent.period)
        if rent_key in rent_keys:
            errors.append(f"Duplicate rental metric key (suburb, type, period): {rent_key}")
        rent_keys.add(rent_key)
        if rent.median_weekly_rent < _MIN_RENT_AUD or rent.median_weekly_rent > _MAX_RENT_AUD:
            errors.append(
                f"Rent out of valid range [${_MIN_RENT_AUD}, ${_MAX_RENT_AUD}] for "
                f"{rent.suburb_name_normalized!r} ({rent.property_type.value}): "
                f"${rent.median_weekly_rent}"
            )
        if rent.sample_count is not None and rent.sample_count < 0:
            errors.append(
                f"Negative sample_count for {rent.suburb_name_normalized!r}: {rent.sample_count}"
            )
        if rent.suburb_name_normalized not in known_suburbs:
            warnings.append(
                f"Rental metric references unknown suburb {rent.suburb_name_normalized!r} "
                "(will be skipped)."
            )
        else:
            suburbs_with_rents.add(rent.suburb_name_normalized)

    suburbs_with_crimes: set[str] = set()
    crime_keys: set[tuple[str, int]] = set()
    for crime in crimes:
        crime_key = (crime.suburb_name_normalized, crime.year)
        if crime_key in crime_keys:
            errors.append(f"Duplicate crime metric key (suburb, year): {crime_key}")
        crime_keys.add(crime_key)
        if crime.year < 2000:
            errors.append(f"Invalid crime year for {crime.suburb_name_normalized!r}: {crime.year}")
        if crime.total_incidents < 0:
            errors.append(
                f"Negative total_incidents for {crime.suburb_name_normalized!r}: "
                f"{crime.total_incidents}"
            )
        if crime.rate_per_100k < 0:
            errors.append(
                f"Negative rate_per_100k for {crime.suburb_name_normalized!r}: "
                f"{crime.rate_per_100k}"
            )
        if crime.suburb_name_normalized not in known_suburbs:
            warnings.append(
                f"Crime metric references unknown suburb {crime.suburb_name_normalized!r} "
                "(will be skipped)."
            )
        else:
            suburbs_with_crimes.add(crime.suburb_name_normalized)

    missing_rent_suburbs = sorted(known_suburbs - suburbs_with_rents)
    if missing_rent_suburbs:
        warnings.append(
            f"{len(missing_rent_suburbs)} suburb(s) have no rental metrics: "
            f"{', '.join(missing_rent_suburbs[:5])}"
        )

    missing_crime_suburbs = sorted(known_suburbs - suburbs_with_crimes)
    if missing_crime_suburbs:
        warnings.append(
            f"{len(missing_crime_suburbs)} suburb(s) have no crime metrics: "
            f"{', '.join(missing_crime_suburbs[:5])}"
        )

    return DataQualityReport(errors=tuple(errors), warnings=tuple(warnings))
