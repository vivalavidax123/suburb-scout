"""CSV and official Victorian XLSX parsers for suburb, rent, and crime datasets."""

import csv
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from itertools import product
from pathlib import Path

import openpyxl
from openpyxl.cell.read_only import ReadOnlyCell

from app.domain.models import CrimeMetricRecord, PropertyType, RentalMetricRecord, SuburbRecord
from app.domain.normalization import (
    normalize_property_type,
    normalize_suburb_name,
    parse_optional_float,
    parse_optional_int,
    slugify_suburb,
    split_dffh_suburb_group,
)

_PERIOD_RE = re.compile(r"\d{4}-Q[1-4]")
_ISO_QUARTER_RE = re.compile(r"\b(\d{4})[- ]?q([1-4])\b")
_QUARTER_YEAR_RE = re.compile(r"\bq([1-4])[- ]?(\d{4})\b")
_MONTH_YEAR_RE = re.compile(r"\b(mar|jun|sep|dec)[a-z]*[- ]?(\d{4})\b")
_QUARTER_END_MONTHS = {"mar": 1, "jun": 2, "sep": 3, "dec": 4}
_QUARTER_LABEL_ROWS = 3
_FORMAT_LITERAL_RE = re.compile(r'"[^"]*"|\\.')


def parse_suburbs_csv(path: Path) -> list[SuburbRecord]:
    """Parse canonical Melbourne suburbs from a UTF-8 CSV file."""
    records: list[SuburbRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name:
                continue
            transit_raw = (row.get("transit_modes") or "").strip()
            transit_modes = tuple(
                mode.strip().lower() for mode in transit_raw.split("|") if mode.strip()
            )
            records.append(
                SuburbRecord(
                    slug=slugify_suburb(name),
                    name=name,
                    name_normalized=normalize_suburb_name(name),
                    postcode=(row.get("postcode") or "").strip(),
                    state=(row.get("state") or "VIC").strip().upper(),
                    lga=(row.get("lga") or "").strip(),
                    region=(row.get("region") or "").strip(),
                    latitude=float(row["latitude"]),
                    longitude=float(row["longitude"]),
                    population=int(row["population"]),
                    cbd_distance_km=float(row["cbd_distance_km"]),
                    cbd_commute_mins=int(row["cbd_commute_mins"]),
                    transit_modes=transit_modes,
                    description=(row.get("description") or "").strip(),
                )
            )
    return records


def parse_rents_csv(path: Path) -> list[RentalMetricRecord]:
    """Parse baseline DFFH-aligned rental metrics from a UTF-8 CSV file."""
    records: list[RentalMetricRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            suburb_raw = (row.get("suburb") or "").strip()
            if not suburb_raw:
                continue
            prop_type = normalize_property_type(row.get("property_type") or "")
            if prop_type is None:
                raise ValueError(f"Unsupported property_type: {row.get('property_type')!r}")
            rent = parse_optional_int(row.get("median_weekly_rent"))
            if rent is None:
                continue
            records.append(
                RentalMetricRecord(
                    suburb_name_normalized=normalize_suburb_name(suburb_raw),
                    property_type=prop_type,
                    period=(row.get("period") or "").strip(),
                    median_weekly_rent=rent,
                    sample_count=parse_optional_int(row.get("sample_count")),
                    annual_change_pct=parse_optional_float(row.get("annual_change_pct")),
                    source="seed_dffh",
                )
            )
    return records


def parse_crime_csv(path: Path) -> list[CrimeMetricRecord]:
    """Parse baseline CSA-aligned crime metrics from a UTF-8 CSV file."""
    records: list[CrimeMetricRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            suburb_raw = (row.get("suburb") or "").strip()
            if not suburb_raw:
                continue
            incidents = parse_optional_int(row.get("total_incidents"))
            rate = parse_optional_float(row.get("rate_per_100k"))
            year = parse_optional_int(row.get("year"))
            if incidents is None or rate is None or year is None:
                continue
            records.append(
                CrimeMetricRecord(
                    suburb_name_normalized=normalize_suburb_name(suburb_raw),
                    year=year,
                    total_incidents=incidents,
                    rate_per_100k=rate,
                    violent_rate_per_100k=parse_optional_float(row.get("violent_rate_per_100k")),
                    property_rate_per_100k=parse_optional_float(row.get("property_rate_per_100k")),
                    source="seed_csa",
                )
            )
    return records


def _find_header_indices(
    rows: list[tuple[object, ...]],
    required_keywords: tuple[str, ...],
) -> tuple[int, list[str]]:
    """Locate the header row matching each keyword in a different column (case-insensitive)."""
    for row_idx, row in enumerate(rows[:20]):
        cells = [str(cell).strip().lower() if cell is not None else "" for cell in row]
        candidates = [
            [col_idx for col_idx, text in enumerate(cells) if keyword in text]
            for keyword in required_keywords
        ]
        # A title such as "Median rents by suburb" is one cell and must not count as a header.
        if any(len(set(combo)) == len(combo) for combo in product(*candidates)):
            return row_idx, cells
    raise ValueError(f"Could not locate header row containing keywords: {required_keywords}")


def _col_by_keyword(
    headers: Sequence[str],
    *keywords: str,
    exclude: int | None = None,
) -> int | None:
    """Return the first column index whose header contains any of the keywords."""
    for idx, header in enumerate(headers):
        if idx != exclude and any(keyword in header for keyword in keywords):
            return idx
    return None


def _quarter_label(cell: object, *, exact: bool) -> str | None:
    """Convert a quarter heading (e.g. 'Dec 2025', 'Q4 2025') to 'YYYY-Qn'."""
    if isinstance(cell, date):
        return f"{cell.year}-Q{(cell.month - 1) // 3 + 1}"
    if not isinstance(cell, str):
        return None
    text = cell.strip().lower()

    def find(pattern: re.Pattern[str]) -> re.Match[str] | None:
        return pattern.fullmatch(text) if exact else pattern.search(text)

    if match := find(_ISO_QUARTER_RE):
        return f"{match[1]}-Q{match[2]}"
    if match := find(_QUARTER_YEAR_RE):
        return f"{match[2]}-Q{match[1]}"
    if match := find(_MONTH_YEAR_RE):
        return f"{match[2]}-Q{_QUARTER_END_MONTHS[match[1]]}"
    return None


def _column_quarter(
    rows: list[tuple[object, ...]],
    header_idx: int,
    column: int,
    group_start: int,
) -> str | None:
    """Find the quarter labelling a column, including merged headings that start to its left."""
    if label := _quarter_label(rows[header_idx][column], exact=False):
        return label
    for row in reversed(rows[max(0, header_idx - _QUARTER_LABEL_ROWS) : header_idx]):
        for col_idx in range(min(column, len(row) - 1), group_start - 1, -1):
            if row[col_idx] is not None:
                if label := _quarter_label(row[col_idx], exact=True):
                    return label
                break
    return None


def _select_dffh_columns(
    rows: list[tuple[object, ...]],
    header_idx: int,
    headers: Sequence[str],
    suburb_col: int,
    period: str,
) -> tuple[int, int | None, int | None]:
    """Return the (median, count, annual change) columns belonging to the requested quarter."""
    median_cols = [
        idx
        for idx, text in enumerate(headers)
        if idx != suburb_col and "median" in text and "change" not in text and "%" not in text
    ]
    if not median_cols:
        raise ValueError("No median rent column found.")

    # Each median's column group starts after the previous median (or the suburb column).
    starts = [
        max((col + 1 for col in (suburb_col, *median_cols) if col < median), default=0)
        for median in median_cols
    ]
    labels = [
        _column_quarter(rows, header_idx, median, start)
        for median, start in zip(median_cols, starts, strict=True)
    ]

    if any(labels):
        matches = [i for i, label in enumerate(labels) if label == period]
        if len(matches) != 1:
            found = ", ".join(sorted({label for label in labels if label}))
            raise ValueError(
                f"Expected exactly one median column for period {period}; "
                f"found {len(matches)} (quarters in sheet: {found})."
            )
        selected = matches[0]
    elif len(median_cols) == 1:
        selected = 0
    else:
        raise ValueError(
            f"Multiple median columns without quarter labels; cannot select period {period}."
        )

    median_col = median_cols[selected]
    if len(median_cols) == 1:
        return (
            median_col,
            _col_by_keyword(headers, "count", "bonds", exclude=suburb_col),
            _col_by_keyword(headers, "change", exclude=suburb_col),
        )

    count_col = next(
        (
            idx
            for idx in range(median_col - 1, starts[selected] - 1, -1)
            if "count" in headers[idx] or "bonds" in headers[idx]
        ),
        None,
    )
    next_col = median_col + 1
    has_change = next_col < len(headers) and "change" in headers[next_col]
    return median_col, count_col, next_col if has_change else None


def _is_percent_format(number_format: str | None) -> bool:
    """Whether Excel displays a number in this format multiplied by 100 with a '%' sign."""
    return "%" in _FORMAT_LITERAL_RE.sub("", number_format or "")


def _parse_change_pct(cell: ReadOnlyCell) -> float | None:
    """Parse an annual change cell into percentage points (4.2 means 4.2%)."""
    value = parse_optional_float(cell.value)
    if value is None:
        return None
    # A cell shown as "4.2%" is stored as 0.042; text such as "4.2%" is already in points.
    if isinstance(cell.value, int | float) and _is_percent_format(cell.number_format):
        return round(value * 100.0, 6)
    return value


def parse_dffh_rent_xlsx(path: Path, *, period: str) -> list[RentalMetricRecord]:
    """Parse official DFFH Moving Annual Rents by Suburb .xlsx workbook.

    Fractional medians are rounded half up to whole dollars.
    """
    if not _PERIOD_RE.fullmatch(period):
        raise ValueError(f"Invalid period {period!r}; expected the form 'YYYY-Qn'.")

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    deduped: dict[tuple[str, PropertyType, str], RentalMetricRecord] = {}
    try:
        for sheet_name in workbook.sheetnames:
            prop_type = normalize_property_type(sheet_name)
            if prop_type is None:
                continue
            sheet = workbook[sheet_name]
            cell_rows = list(sheet.iter_rows())
            rows = [tuple(cell.value for cell in cell_row) for cell_row in cell_rows]
            if not rows:
                continue
            header_idx, headers = _find_header_indices(rows, ("suburb", "median"))
            suburb_col = _col_by_keyword(headers, "suburb")
            if suburb_col is None:
                continue
            median_col, count_col, change_col = _select_dffh_columns(
                rows, header_idx, headers, suburb_col, period
            )

            data_start = header_idx + 1
            for row, cells in zip(rows[data_start:], cell_rows[data_start:], strict=True):
                if suburb_col >= len(row) or median_col >= len(row):
                    continue
                raw_suburb = row[suburb_col]
                if raw_suburb is None:
                    continue
                median_value = parse_optional_float(row[median_col])
                if median_value is None:
                    continue
                median_rent = math.floor(median_value + 0.5)
                sample_count = (
                    parse_optional_int(row[count_col])
                    if count_col is not None and count_col < len(row)
                    else None
                )
                annual_change = (
                    _parse_change_pct(cells[change_col])
                    if change_col is not None and change_col < len(cells)
                    else None
                )
                for member in split_dffh_suburb_group(str(raw_suburb)):
                    norm = normalize_suburb_name(member)
                    if not norm:
                        continue
                    deduped[(norm, prop_type, period)] = RentalMetricRecord(
                        suburb_name_normalized=norm,
                        property_type=prop_type,
                        period=period,
                        median_weekly_rent=median_rent,
                        sample_count=sample_count,
                        annual_change_pct=annual_change,
                        source="dffh_xlsx",
                    )
    finally:
        workbook.close()

    if not deduped:
        raise ValueError(
            f"No usable rent records in {path}; check the worksheet names and contents."
        )
    return list(deduped.values())


def _is_year(cell: object, year: int) -> bool:
    """Whether a year cell holds the target year; footnote and total labels do not."""
    try:
        return parse_optional_int(cell) == year
    except ValueError:
        return False


def _find_crime_table(rows: list[tuple[object, ...]]) -> tuple[int, int, int, int] | None:
    """Return (header row, suburb, count, year) indices if the sheet is a suburb crime table."""
    for keyword in ("offence", "incident"):
        try:
            header_idx, headers = _find_header_indices(rows, ("suburb", keyword))
        except ValueError:
            continue
        suburb_col = _col_by_keyword(headers, "suburb")
        count_col = _col_by_keyword(headers, "offence count", "incidents", "count")
        year_col = _col_by_keyword(headers, "year")
        if suburb_col is None or count_col is None or year_col is None:
            return None
        return header_idx, suburb_col, count_col, year_col
    return None


def parse_csa_crime_xlsx(
    path: Path,
    *,
    year: int,
    suburb_populations: Mapping[str, int],
) -> list[CrimeMetricRecord]:
    """Parse official CSA Victoria Recorded Offences .xlsx workbook for a target year.

    Exactly one worksheet may hold suburb, year, and count columns, so that
    overlapping tables are never added together.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    incidents_by_suburb: dict[str, int] = defaultdict(int)
    try:
        candidates: list[tuple[str, list[tuple[object, ...]], tuple[int, int, int, int]]] = []
        for sheet_name in workbook.sheetnames:
            rows = list(workbook[sheet_name].iter_rows(values_only=True))
            if table := _find_crime_table(rows):
                candidates.append((sheet_name, rows, table))

        if not candidates:
            raise ValueError(
                f"No worksheet in {path} contained suburb, year, and "
                "offence/incident count columns."
            )
        if len(candidates) > 1:
            names = ", ".join(repr(name) for name, _, _ in candidates)
            raise ValueError(
                f"Multiple worksheets in {path} contain suburb crime data ({names}); "
                "keep only the one to import."
            )

        _, rows, (header_idx, suburb_col, count_col, year_col) = candidates[0]
        for row in rows[header_idx + 1 :]:
            if suburb_col >= len(row) or count_col >= len(row) or year_col >= len(row):
                continue
            if not _is_year(row[year_col], year):
                continue
            raw_suburb = row[suburb_col]
            if raw_suburb is None:
                continue
            count = parse_optional_int(row[count_col])
            if count is None:
                continue
            norm = normalize_suburb_name(str(raw_suburb))
            if norm:
                incidents_by_suburb[norm] += count
    finally:
        workbook.close()

    records: list[CrimeMetricRecord] = []
    for suburb_norm, total_incidents in sorted(incidents_by_suburb.items()):
        population = suburb_populations.get(suburb_norm)
        if population is None or population <= 0:
            continue
        rate_per_100k = round((total_incidents / population) * 100_000.0, 1)
        records.append(
            CrimeMetricRecord(
                suburb_name_normalized=suburb_norm,
                year=year,
                total_incidents=total_incidents,
                rate_per_100k=rate_per_100k,
                source="csa_xlsx",
            )
        )
    if not records:
        raise ValueError(
            f"No usable crime records in {path} for year {year}; check the year and suburb names."
        )
    return records
