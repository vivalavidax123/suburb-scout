"""Idempotent data ingestion orchestrator and CLI entrypoint."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import get_settings
from app.domain.models import CrimeMetricRecord, RentalMetricRecord, SuburbRecord
from app.repositories.db import create_db_engine, create_session_factory
from app.repositories.suburb_repo import SuburbRepository
from app.services.ingestion_parsers import (
    parse_crime_csv,
    parse_csa_crime_xlsx,
    parse_dffh_rent_xlsx,
    parse_rents_csv,
    parse_suburbs_csv,
)
from app.services.ingestion_quality import validate_ingestion_batch

DEFAULT_SEED_DIR = Path("data/seed")
_MAX_SOURCE_NAME_LEN = 100  # ingestion_runs.source_name column width
_MAX_ERROR_LEN = 1000


@dataclass(frozen=True, slots=True)
class IngestionSummary:
    """Summary returned after an ingestion run completes."""

    source_name: str
    suburbs_upserted: int
    rents_upserted: int
    rents_skipped: int
    crimes_upserted: int
    crimes_skipped: int
    warnings: tuple[str, ...]


class IngestionService:
    """Coordinates validation, idempotent upserts, and audit logging."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._repo = SuburbRepository(session)

    def ingest(
        self,
        suburbs: Sequence[SuburbRecord],
        rents: Sequence[RentalMetricRecord],
        crimes: Sequence[CrimeMetricRecord],
        *,
        source_name: str,
    ) -> IngestionSummary:
        """Validate and idempotently persist suburb, rental, and crime batches."""
        started_at = datetime.now(UTC)
        total_processed = len(suburbs) + len(rents) + len(crimes)
        source_name = source_name[:_MAX_SOURCE_NAME_LEN]
        report = validate_ingestion_batch(suburbs, rents, crimes)

        if not report.is_valid:
            validation_error = ValueError(
                f"Data quality validation failed: {'; '.join(report.errors)}"
            )
            self._record_failure(
                validation_error,
                source_name=source_name,
                rows_processed=total_processed,
                started_at=started_at,
                warnings=[*report.errors, *report.warnings],
            )
            raise validation_error

        try:
            suburbs_upserted = self._repo.upsert_suburbs(suburbs)
            suburb_ids = self._repo.get_suburb_id_map()
            rents_upserted, rents_skipped = self._repo.upsert_rental_metrics(rents, suburb_ids)
            crimes_upserted, crimes_skipped = self._repo.upsert_crime_metrics(crimes, suburb_ids)

            self._repo.record_ingestion_run(
                source_name=source_name,
                status="succeeded",
                rows_processed=total_processed,
                rows_upserted=suburbs_upserted + rents_upserted + crimes_upserted,
                rows_skipped=rents_skipped + crimes_skipped,
                warnings=report.warnings,
                started_at=started_at,
                finished_at=datetime.now(UTC),
            )
            self._session.commit()
        except Exception as error:
            self._record_failure(
                error,
                source_name=source_name,
                rows_processed=total_processed,
                started_at=started_at,
            )
            raise

        return IngestionSummary(
            source_name=source_name,
            suburbs_upserted=suburbs_upserted,
            rents_upserted=rents_upserted,
            rents_skipped=rents_skipped,
            crimes_upserted=crimes_upserted,
            crimes_skipped=crimes_skipped,
            warnings=report.warnings,
        )

    def ingest_from_files(
        self,
        *,
        seed_dir: Path = DEFAULT_SEED_DIR,
        dffh_xlsx: Path | None = None,
        csa_xlsx: Path | None = None,
        period: str = "2025-Q4",
        crime_year: int = 2025,
    ) -> IngestionSummary:
        """Load data from baseline CSVs or official Victorian .xlsx files and ingest."""
        source_parts = ["seed_baseline"]
        if dffh_xlsx is not None:
            source_parts.append(f"dffh:{dffh_xlsx.name}")
        if csa_xlsx is not None:
            source_parts.append(f"csa:{csa_xlsx.name}")
        source_name = "+".join(source_parts)[:_MAX_SOURCE_NAME_LEN]
        started_at = datetime.now(UTC)

        try:
            suburbs = parse_suburbs_csv(seed_dir / "melbourne_suburbs.csv")
            populations = {suburb.name_normalized: suburb.population for suburb in suburbs}

            if dffh_xlsx is not None:
                rents = parse_dffh_rent_xlsx(dffh_xlsx, period=period)
                if not any(rent.suburb_name_normalized in populations for rent in rents):
                    raise ValueError(f"No rent records in {dffh_xlsx} match a known suburb.")
            else:
                rents = parse_rents_csv(seed_dir / "dffh_rents_sample.csv")

            if csa_xlsx is not None:
                crimes = parse_csa_crime_xlsx(
                    csa_xlsx, year=crime_year, suburb_populations=populations
                )
            else:
                crimes = parse_crime_csv(seed_dir / "csa_crime_sample.csv")
        except Exception as error:
            self._record_failure(
                error, source_name=source_name, rows_processed=0, started_at=started_at
            )
            raise

        return self.ingest(suburbs, rents, crimes, source_name=source_name)

    def _record_failure(
        self,
        error: Exception,
        *,
        source_name: str,
        rows_processed: int,
        started_at: datetime,
        warnings: Sequence[str] | None = None,
    ) -> None:
        """Roll back partial work and persist a failed audit entry without masking the error."""
        audit_warnings = (
            list(warnings)
            if warnings is not None
            else [f"{type(error).__name__}: {error}"[:_MAX_ERROR_LEN]]
        )
        try:
            self._session.rollback()
            self._repo.record_ingestion_run(
                source_name=source_name,
                status="failed",
                rows_processed=rows_processed,
                rows_upserted=0,
                rows_skipped=rows_processed,
                warnings=audit_warnings,
                started_at=started_at,
                finished_at=datetime.now(UTC),
            )
            self._session.commit()
        except Exception as audit_error:
            error.add_note(f"Could not record the failed ingestion run: {audit_error}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotently ingest Victorian suburb, rental, and crime datasets."
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=DEFAULT_SEED_DIR,
        help="Directory containing baseline CSV files (default: data/seed).",
    )
    parser.add_argument(
        "--dffh-xlsx",
        type=Path,
        default=None,
        help="Optional path to official DFFH Moving Annual Rents .xlsx workbook.",
    )
    parser.add_argument(
        "--csa-xlsx",
        type=Path,
        default=None,
        help="Optional path to official CSA Victoria Recorded Offences .xlsx workbook.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="2025-Q4",
        help="Quarter label for DFFH .xlsx ingestion (default: 2025-Q4).",
    )
    parser.add_argument(
        "--crime-year",
        type=int,
        default=2025,
        help="Target year for CSA .xlsx ingestion (default: 2025).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the Phase 1 ingestion pipeline."""
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as session:
            service = IngestionService(session)
            summary = service.ingest_from_files(
                seed_dir=args.seed_dir,
                dffh_xlsx=args.dffh_xlsx,
                csa_xlsx=args.csa_xlsx,
                period=args.period,
                crime_year=args.crime_year,
            )
    finally:
        engine.dispose()

    print(
        f"Ingestion complete ({summary.source_name}): "
        f"suburbs={summary.suburbs_upserted}, "
        f"rents={summary.rents_upserted} (skipped={summary.rents_skipped}), "
        f"crimes={summary.crimes_upserted} (skipped={summary.crimes_skipped}), "
        f"warnings={len(summary.warnings)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
