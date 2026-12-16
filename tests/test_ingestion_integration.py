"""PostgreSQL integration tests verifying idempotent ingestion and source precedence."""

from pathlib import Path

import openpyxl
import pytest
from sqlalchemy import delete, func, select

from app.config import get_settings
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.orm import CrimeMetricORM, IngestionRunORM, RentalMetricORM, SuburbORM
from app.services.ingestion import IngestionService


def _write_fixture_csvs(directory: Path, *, rent_north: int) -> None:
    (directory / "melbourne_suburbs.csv").write_text(
        "\n".join(
            [
                (
                    "name,postcode,state,lga,region,latitude,longitude,population,"
                    "cbd_distance_km,cbd_commute_mins,transit_modes,description"
                ),
                (
                    "Testville North,3999,VIC,TestLGA,Inner,-37.80,144.96,10000,"
                    "4.0,18,train|tram,Quiet synthetic test suburb."
                ),
                (
                    "Testville South,3998,VIC,TestLGA,Inner,-37.85,144.98,12000,"
                    "6.0,24,bus,Synthetic bus-only test suburb."
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / "dffh_rents_sample.csv").write_text(
        "\n".join(
            [
                "suburb,property_type,period,median_weekly_rent,sample_count,annual_change_pct",
                f"Testville North,1br_flat,2025-Q4,{rent_north},80,4.0",
                "Testville South,1br_flat,2025-Q4,430,65,3.5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (directory / "csa_crime_sample.csv").write_text(
        "\n".join(
            [
                "suburb,year,total_incidents,rate_per_100k,violent_rate_per_100k,property_rate_per_100k",
                "Testville North,2025,450,4500.0,600.0,3100.0",
                "Testville South,2025,600,5000.0,700.0,3400.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_official_workbooks(directory: Path) -> tuple[Path, Path]:
    dffh_path = directory / "official_dffh.xlsx"
    dffh_wb = openpyxl.Workbook()
    dffh_ws = dffh_wb.active
    assert dffh_ws is not None
    dffh_ws.title = "1 bedroom flat"
    dffh_ws.append(["Suburb", "Count", "Median"])
    dffh_ws.append(["Testville North", 95, "$540"])
    dffh_wb.save(dffh_path)

    csa_path = directory / "official_csa.xlsx"
    csa_wb = openpyxl.Workbook()
    csa_ws = csa_wb.active
    assert csa_ws is not None
    csa_ws.title = "Table 01"
    csa_ws.append(["Year", "Suburb", "Offence Count"])
    csa_ws.append([2025, "Testville North", 320])
    csa_wb.save(csa_path)

    return dffh_path, csa_path


@pytest.mark.integration
def test_ingestion_is_idempotent_and_updates_existing_rows(tmp_path: Path) -> None:
    """Running ingestion twice with updated rent updates in place without duplicating rows."""
    engine = create_db_engine(get_settings().database_url)
    session_factory = create_session_factory(engine)
    test_names = ("testville north", "testville south")

    with session_factory() as init_session:
        max_run_id_before = init_session.scalar(select(func.max(IngestionRunORM.id))) or 0

    try:
        with session_factory() as session:
            _write_fixture_csvs(tmp_path, rent_north=480)
            service = IngestionService(session)
            summary_1 = service.ingest_from_files(seed_dir=tmp_path)
            assert summary_1.suburbs_upserted == 2
            assert summary_1.rents_upserted == 2
            assert summary_1.crimes_upserted == 2

            _write_fixture_csvs(tmp_path, rent_north=505)
            summary_2 = service.ingest_from_files(seed_dir=tmp_path)
            assert summary_2.suburbs_upserted == 2
            assert summary_2.rents_upserted == 2
            assert summary_2.crimes_upserted == 2

            suburb_count = session.scalar(
                select(func.count(SuburbORM.id)).where(SuburbORM.name_normalized.in_(test_names))
            )
            assert suburb_count == 2

            north = session.scalar(
                select(SuburbORM).where(SuburbORM.name_normalized == "testville north")
            )
            assert north is not None

            rent_rows = session.scalars(
                select(RentalMetricORM).where(RentalMetricORM.suburb_id == north.id)
            ).all()
            assert len(rent_rows) == 1
            assert rent_rows[0].median_weekly_rent == 505
            assert rent_rows[0].source == "seed_dffh"

            crime_rows = session.scalars(
                select(CrimeMetricORM).where(CrimeMetricORM.suburb_id == north.id)
            ).all()
            assert len(crime_rows) == 1
            assert crime_rows[0].total_incidents == 450
            assert crime_rows[0].source == "seed_csa"
    finally:
        with session_factory() as cleanup_session:
            cleanup_session.execute(
                delete(SuburbORM).where(SuburbORM.name_normalized.in_(test_names))
            )
            cleanup_session.execute(
                delete(IngestionRunORM).where(IngestionRunORM.id > max_run_id_before)
            )
            cleanup_session.commit()
        engine.dispose()


@pytest.mark.integration
def test_official_xlsx_rows_survive_subsequent_seed_ingest(tmp_path: Path) -> None:
    """Re-running seed CSV ingestion must never overwrite official workbook rows."""
    engine = create_db_engine(get_settings().database_url)
    session_factory = create_session_factory(engine)
    test_names = ("testville north", "testville south")

    with session_factory() as init_session:
        max_run_id_before = init_session.scalar(select(func.max(IngestionRunORM.id))) or 0

    try:
        _write_fixture_csvs(tmp_path, rent_north=480)
        dffh_xlsx, csa_xlsx = _write_official_workbooks(tmp_path)

        with session_factory() as session:
            service = IngestionService(session)
            official_summary = service.ingest_from_files(
                seed_dir=tmp_path,
                dffh_xlsx=dffh_xlsx,
                csa_xlsx=csa_xlsx,
                period="2025-Q4",
                crime_year=2025,
            )
            assert official_summary.rents_upserted == 1
            assert official_summary.crimes_upserted == 1

            # Re-run plain seed ingest -> Testville North official rows must be protected.
            seed_summary = service.ingest_from_files(seed_dir=tmp_path)
            assert seed_summary.rents_upserted == 1  # Only Testville South inserted
            assert seed_summary.rents_skipped == 1  # Testville North official row preserved
            assert seed_summary.crimes_upserted == 1
            assert seed_summary.crimes_skipped == 1

            north = session.scalar(
                select(SuburbORM).where(SuburbORM.name_normalized == "testville north")
            )
            assert north is not None

            rent = session.scalar(
                select(RentalMetricORM).where(RentalMetricORM.suburb_id == north.id)
            )
            assert rent is not None
            assert rent.median_weekly_rent == 540
            assert rent.source == "dffh_xlsx"

            crime = session.scalar(
                select(CrimeMetricORM).where(CrimeMetricORM.suburb_id == north.id)
            )
            assert crime is not None
            assert crime.total_incidents == 320
            assert crime.source == "csa_xlsx"
    finally:
        with session_factory() as cleanup_session:
            cleanup_session.execute(
                delete(SuburbORM).where(SuburbORM.name_normalized.in_(test_names))
            )
            cleanup_session.execute(
                delete(IngestionRunORM).where(IngestionRunORM.id > max_run_id_before)
            )
            cleanup_session.commit()
        engine.dispose()
