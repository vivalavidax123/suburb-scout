"""Unit tests for CSV/XLSX ingestion parsers and data-quality validation."""

from collections.abc import Callable, Sequence
from pathlib import Path
from unittest.mock import MagicMock

import openpyxl
import pytest
from sqlalchemy.dialects.postgresql.base import PGDialect

from app.domain.models import CrimeMetricRecord, PropertyType, RentalMetricRecord, SuburbRecord
from app.repositories.suburb_repo import SuburbRepository
from app.services.ingestion import DEFAULT_SEED_DIR, IngestionService
from app.services.ingestion_parsers import (
    parse_crime_csv,
    parse_csa_crime_xlsx,
    parse_dffh_rent_xlsx,
    parse_rents_csv,
    parse_suburbs_csv,
)
from app.services.ingestion_quality import validate_ingestion_batch


def test_seed_dataset_parses_and_passes_quality_gate() -> None:
    suburbs = parse_suburbs_csv(DEFAULT_SEED_DIR / "melbourne_suburbs.csv")
    rents = parse_rents_csv(DEFAULT_SEED_DIR / "dffh_rents_sample.csv")
    crimes = parse_crime_csv(DEFAULT_SEED_DIR / "csa_crime_sample.csv")

    assert len(suburbs) >= 35
    assert len(rents) >= len(suburbs) * 4
    assert len(crimes) == len(suburbs)

    report = validate_ingestion_batch(suburbs, rents, crimes)
    assert report.is_valid, f"Unexpected seed errors: {report.errors}"
    assert report.warnings == ()


def test_parse_dffh_rent_xlsx_handles_grouped_suburbs_and_suppressed_cells(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "dffh_sample.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "1 bedroom flat"
    ws.append(["Victorian Rental Report - Moving Annual Rents"])
    ws.append(["Suburb", "Count", "Median", "Annual Change %"])
    ws.append(["Carlton-Parkville", 120, "$510", "4.2%"])
    ws.append(["Small Town", 5, "-", "-"])
    wb.save(xlsx_path)

    records = parse_dffh_rent_xlsx(xlsx_path, period="2026-Q1")

    by_suburb = {r.suburb_name_normalized: r for r in records}
    assert set(by_suburb) == {"carlton", "parkville"}
    assert by_suburb["carlton"].property_type == PropertyType.ONE_BR_FLAT
    assert by_suburb["carlton"].median_weekly_rent == 510
    assert by_suburb["carlton"].sample_count == 120
    assert by_suburb["parkville"].period == "2026-Q1"


def test_parse_csa_crime_xlsx_aggregates_incidents_and_computes_rate(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "csa_sample.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Table 01"
    ws.append(["Year", "Suburb/Town Name", "Offence Count"])
    ws.append([2025, "Carlton", 300])
    ws.append([2025, "Carlton", 200])
    ws.append([2024, "Carlton", 999])  # Different year should be ignored.
    ws.append([2025, "UnknownPlace", 50])  # Missing population should be skipped.
    wb.save(xlsx_path)

    records = parse_csa_crime_xlsx(xlsx_path, year=2025, suburb_populations={"carlton": 20000})

    assert len(records) == 1
    assert records[0].suburb_name_normalized == "carlton"
    assert records[0].total_incidents == 500
    assert records[0].rate_per_100k == 2500.0


def test_validate_ingestion_batch_catches_errors_and_emits_warnings() -> None:
    bad_suburb = SuburbRecord(
        slug="bad-town",
        name="Bad Town",
        name_normalized="bad town",
        postcode="2000",  # NSW postcode, not VIC 3xxx
        state="VIC",
        lga="Test",
        region="Inner",
        latitude=-37.8,
        longitude=144.9,
        population=0,  # Invalid non-positive population
        cbd_distance_km=5.0,
        cbd_commute_mins=20,
        transit_modes=("train",),
        description="Test",
    )
    bad_rent = RentalMetricRecord(
        suburb_name_normalized="ghost suburb",
        property_type=PropertyType.ONE_BR_FLAT,
        period="2025-Q4",
        median_weekly_rent=50,  # Below minimum $100
    )
    bad_crime = CrimeMetricRecord(
        suburb_name_normalized="bad town",
        year=2025,
        total_incidents=-1,
        rate_per_100k=-5.0,
    )

    report = validate_ingestion_batch([bad_suburb], [bad_rent], [bad_crime])

    assert not report.is_valid
    assert any("postcode" in err for err in report.errors)
    assert any("population" in err for err in report.errors)
    assert any("Rent out of valid range" in err for err in report.errors)
    assert any("total_incidents" in err for err in report.errors)
    assert any("ghost suburb" in warn for warn in report.warnings)


def _write_workbook(path: Path, title: str, rows: Sequence[Sequence[object]]) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = title
    for row in rows:
        ws.append(list(row))
    wb.save(path)
    return path


def test_dffh_title_row_with_both_keywords_is_not_the_header(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "dffh.xlsx",
        "1 bedroom flat",
        [["Median rents by suburb"], ["Suburb", "Count", "Median"], ["Carlton", 10, 500]],
    )

    records = parse_dffh_rent_xlsx(path, period="2025-Q4")

    assert [r.median_weekly_rent for r in records] == [500]


def test_csa_title_row_with_both_keywords_is_not_the_header(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "csa.xlsx",
        "Table 01",
        [
            ["Offences recorded by suburb/town"],
            ["Year", "Suburb/Town Name", "Offence Count"],
            [2025, "Carlton", 100],
        ],
    )

    records = parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})

    assert [r.total_incidents for r in records] == [100]


def test_dffh_rounds_fractional_median_half_up(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "dffh.xlsx",
        "1 bedroom flat",
        [["Suburb", "Count", "Median"], ["Carlton", 10, "$472.50"]],
    )

    assert parse_dffh_rent_xlsx(path, period="2025-Q4")[0].median_weekly_rent == 473


_MULTI_QUARTER_ROWS: list[list[object]] = [
    ["Moving annual rents by suburb"],
    [None, "Sep 2025", None, "Dec 2025", None],
    ["Suburb", "Count", "Median", "Count", "Median"],
    ["Carlton", 11, 480, 22, 510],
]


@pytest.mark.parametrize(
    ("period", "count", "median"),
    [("2025-Q3", 11, 480), ("2025-Q4", 22, 510)],
)
def test_dffh_selects_columns_for_requested_quarter(
    tmp_path: Path, period: str, count: int, median: int
) -> None:
    path = _write_workbook(tmp_path / "dffh.xlsx", "1 bedroom flat", _MULTI_QUARTER_ROWS)

    (record,) = parse_dffh_rent_xlsx(path, period=period)

    assert (record.sample_count, record.median_weekly_rent) == (count, median)


@pytest.mark.parametrize(
    ("rows", "period", "message"),
    [
        (_MULTI_QUARTER_ROWS, "2026-Q1", "period 2026-Q1"),
        (_MULTI_QUARTER_ROWS[2:], "2025-Q4", "without quarter labels"),
        (_MULTI_QUARTER_ROWS, "Dec 2025", "Invalid period"),
    ],
)
def test_dffh_rejects_unverifiable_period(
    tmp_path: Path, rows: list[list[object]], period: str, message: str
) -> None:
    path = _write_workbook(tmp_path / "dffh.xlsx", "1 bedroom flat", rows)

    with pytest.raises(ValueError, match=message):
        parse_dffh_rent_xlsx(path, period=period)


def test_dffh_wrong_workbook_raises(tmp_path: Path) -> None:
    path = _write_workbook(tmp_path / "wrong.xlsx", "Notes", [["Suburb", "Median"]])

    with pytest.raises(ValueError, match="No usable rent records"):
        parse_dffh_rent_xlsx(path, period="2025-Q4")


def test_csa_missing_year_raises(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "csa.xlsx",
        "Table 01",
        [["Year", "Suburb", "Offence Count"], [2024, "Carlton", 100]],
    )

    with pytest.raises(ValueError, match="for year 2025"):
        parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})


def test_csa_without_year_column_raises(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "csa_no_year.xlsx",
        "Table 01",
        [["Suburb", "Offence Count"], ["Carlton", 100]],
    )

    with pytest.raises(ValueError, match="suburb, year, and offence/incident count"):
        parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})


def test_seed_csv_parsers_tag_illustrative_sources() -> None:
    rents = parse_rents_csv(DEFAULT_SEED_DIR / "dffh_rents_sample.csv")
    crimes = parse_crime_csv(DEFAULT_SEED_DIR / "csa_crime_sample.csv")

    assert all(record.source == "seed_dffh" for record in rents)
    assert all(record.source == "seed_csa" for record in crimes)


def test_quality_gate_rejects_duplicate_metric_keys() -> None:
    suburbs = parse_suburbs_csv(DEFAULT_SEED_DIR / "melbourne_suburbs.csv")
    rents = parse_rents_csv(DEFAULT_SEED_DIR / "dffh_rents_sample.csv")
    crimes = parse_crime_csv(DEFAULT_SEED_DIR / "csa_crime_sample.csv")

    report = validate_ingestion_batch(suburbs, [*rents, rents[0]], [*crimes, crimes[0]])

    assert any("Duplicate rental metric key" in err for err in report.errors)
    assert any("Duplicate crime metric key" in err for err in report.errors)


def _service_with_mocks() -> tuple[IngestionService, MagicMock]:
    calls = MagicMock()
    calls.repo.upsert_suburbs.return_value = 0
    calls.repo.upsert_rental_metrics.return_value = (0, 0)
    calls.repo.upsert_crime_metrics.return_value = (0, 0)
    service = IngestionService(calls.session)
    service._repo = calls.repo
    return service, calls


def _assert_failed_run_recorded_after_rollback(calls: MagicMock) -> None:
    names = [name for name, _, _ in calls.mock_calls]
    assert names[-3:] == ["session.rollback", "repo.record_ingestion_run", "session.commit"]
    assert calls.repo.record_ingestion_run.call_args.kwargs["status"] == "failed"


def test_database_error_rolls_back_and_records_failed_run() -> None:
    service, calls = _service_with_mocks()
    calls.repo.upsert_suburbs.side_effect = RuntimeError("database exploded")

    with pytest.raises(RuntimeError, match="database exploded"):
        service.ingest_from_files()

    _assert_failed_run_recorded_after_rollback(calls)


def test_parser_error_records_failed_run(tmp_path: Path) -> None:
    service, calls = _service_with_mocks()

    with pytest.raises(FileNotFoundError):
        service.ingest_from_files(seed_dir=tmp_path)

    _assert_failed_run_recorded_after_rollback(calls)
    calls.repo.upsert_suburbs.assert_not_called()


def test_workbook_without_known_suburbs_records_failed_run(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "dffh.xlsx",
        "1 bedroom flat",
        [["Suburb", "Median"], ["Nowhere Special", 500]],
    )
    service, calls = _service_with_mocks()

    with pytest.raises(ValueError, match="match a known suburb"):
        service.ingest_from_files(dffh_xlsx=path)

    _assert_failed_run_recorded_after_rollback(calls)


def test_audit_failure_does_not_mask_original_error() -> None:
    service, calls = _service_with_mocks()
    calls.repo.upsert_suburbs.side_effect = RuntimeError("original")
    calls.repo.record_ingestion_run.side_effect = OSError("audit down")

    with pytest.raises(RuntimeError, match="original"):
        service.ingest_from_files()


def test_seed_precedence_treats_underscore_literally() -> None:
    session = MagicMock()
    record = CrimeMetricRecord(
        suburb_name_normalized="carlton", year=2025, total_incidents=1, rate_per_100k=1.0
    )

    SuburbRepository(session).upsert_crime_metrics([record], {"carlton": 1})

    statement = session.execute.call_args.args[0]
    dialect = PGDialect()  # type: ignore[no-untyped-call]
    assert "ESCAPE" in str(statement.compile(dialect=dialect))


@pytest.mark.parametrize("footnote", ["Source: Crime Statistics Agency", "Total"])
def test_csa_skips_footnote_and_total_rows(tmp_path: Path, footnote: str) -> None:
    path = _write_workbook(
        tmp_path / "csa.xlsx",
        "Table 01",
        [["Year", "Suburb", "Offence Count"], [2025, "Carlton", 100], [footnote]],
    )

    records = parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})

    assert [r.total_incidents for r in records] == [100]


def test_csa_keeps_strict_count_parsing_on_target_year_rows(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "csa.xlsx",
        "Table 01",
        [["Year", "Suburb", "Offence Count"], [2025, "Carlton", "lots"]],
    )

    with pytest.raises(ValueError, match="Invalid numeric value"):
        parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})


def test_csa_rejects_multiple_suburb_tables(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    first = wb.active
    assert first is not None
    first.title = "By offence"
    for sheet in (first, wb.create_sheet("Summary")):
        sheet.append(["Year", "Suburb", "Offence Count"])
        sheet.append([2025, "Carlton", 100])
    path = tmp_path / "csa.xlsx"
    wb.save(path)

    with pytest.raises(ValueError, match="'By offence', 'Summary'"):
        parse_csa_crime_xlsx(path, year=2025, suburb_populations={"carlton": 10000})


def test_dffh_median_column_is_not_read_as_annual_change(tmp_path: Path) -> None:
    path = _write_workbook(
        tmp_path / "dffh.xlsx",
        "1 bedroom flat",
        [["Suburb", "Count", "Moving Annual Median"], ["Carlton", 10, 500]],
    )

    (record,) = parse_dffh_rent_xlsx(path, period="2025-Q4")

    assert record.median_weekly_rent == 500
    assert record.annual_change_pct is None


@pytest.mark.parametrize(
    ("value", "number_format", "expected"),
    [
        (0.042, "0.0%", 4.2),
        (-0.015, "0%", -1.5),
        (4.2, "General", 4.2),
        (4.2, '0.0"%"', 4.2),
        (4.2, "0.0\\%", 4.2),
        ("4.2%", "General", 4.2),
    ],
)
def test_dffh_annual_change_is_stored_in_percentage_points(
    tmp_path: Path, value: float | str, number_format: str, expected: float
) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "1 bedroom flat"
    ws.append(["Suburb", "Median", "Annual Change"])
    ws.append(["Carlton", 500, value])
    ws["C2"].number_format = number_format
    path = tmp_path / "dffh.xlsx"
    wb.save(path)

    (record,) = parse_dffh_rent_xlsx(path, period="2025-Q4")

    assert record.annual_change_pct == expected


@pytest.mark.parametrize(
    ("parser", "filename"),
    [
        (parse_suburbs_csv, "melbourne_suburbs.csv"),
        (parse_rents_csv, "dffh_rents_sample.csv"),
        (parse_crime_csv, "csa_crime_sample.csv"),
    ],
)
def test_csv_parsers_accept_utf8_bom(
    tmp_path: Path, parser: Callable[[Path], Sequence[object]], filename: str
) -> None:
    original = DEFAULT_SEED_DIR / filename
    with_bom = tmp_path / filename
    with_bom.write_text(original.read_text(encoding="utf-8"), encoding="utf-8-sig")

    assert parser(with_bom) == parser(original)
