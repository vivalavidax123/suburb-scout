"""Repository implementing idempotent PostgreSQL upserts and suburb lookups."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from sqlalchemy import func, not_, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, selectinload

from app.domain.models import CrimeMetricRecord, RentalMetricRecord, SuburbRecord
from app.repositories.orm import CrimeMetricORM, IngestionRunORM, RentalMetricORM, SuburbORM


class SuburbRepository:
    """Data access layer for suburb master data, metrics, and ingestion audit logs."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert_suburbs(self, records: Sequence[SuburbRecord]) -> int:
        """Idempotently insert or update suburbs keyed on name_normalized."""
        if not records:
            return 0

        payload = [
            {
                "slug": record.slug,
                "name": record.name,
                "name_normalized": record.name_normalized,
                "postcode": record.postcode,
                "state": record.state,
                "lga": record.lga,
                "region": record.region,
                "latitude": record.latitude,
                "longitude": record.longitude,
                "population": record.population,
                "cbd_distance_km": record.cbd_distance_km,
                "cbd_commute_mins": record.cbd_commute_mins,
                "transit_modes": list(record.transit_modes),
                "description": record.description,
            }
            for record in records
        ]

        stmt = pg_insert(SuburbORM).values(payload)
        stmt = stmt.on_conflict_do_update(
            index_elements=["name_normalized"],
            set_={
                "slug": stmt.excluded.slug,
                "name": stmt.excluded.name,
                "postcode": stmt.excluded.postcode,
                "state": stmt.excluded.state,
                "lga": stmt.excluded.lga,
                "region": stmt.excluded.region,
                "latitude": stmt.excluded.latitude,
                "longitude": stmt.excluded.longitude,
                "population": stmt.excluded.population,
                "cbd_distance_km": stmt.excluded.cbd_distance_km,
                "cbd_commute_mins": stmt.excluded.cbd_commute_mins,
                "transit_modes": stmt.excluded.transit_modes,
                "description": stmt.excluded.description,
                "updated_at": func.now(),
            },
        )
        self._session.execute(stmt)
        return len(payload)

    def get_suburb_id_map(self) -> dict[str, int]:
        """Return a mapping of normalized suburb name to database primary key."""
        rows = self._session.execute(select(SuburbORM.name_normalized, SuburbORM.id)).all()
        return {name_normalized: suburb_id for name_normalized, suburb_id in rows}

    def upsert_rental_metrics(
        self,
        records: Sequence[RentalMetricRecord],
        suburb_ids: Mapping[str, int],
    ) -> tuple[int, int]:
        """Idempotently upsert rental metrics; returns (upserted_count, skipped_count)."""
        payload: list[dict[str, object]] = []
        skipped = 0

        for record in records:
            suburb_id = suburb_ids.get(record.suburb_name_normalized)
            if suburb_id is None:
                skipped += 1
                continue
            payload.append(
                {
                    "suburb_id": suburb_id,
                    "property_type": record.property_type.value,
                    "period": record.period,
                    "median_weekly_rent": record.median_weekly_rent,
                    "sample_count": record.sample_count,
                    "annual_change_pct": record.annual_change_pct,
                    "source": record.source,
                }
            )

        if not payload:
            return 0, skipped

        stmt = pg_insert(RentalMetricORM).values(payload)
        upsert_stmt = stmt.on_conflict_do_update(
            constraint="uq_rental_metrics_suburb_type_period",
            set_={
                "median_weekly_rent": stmt.excluded.median_weekly_rent,
                "sample_count": stmt.excluded.sample_count,
                "annual_change_pct": stmt.excluded.annual_change_pct,
                "source": stmt.excluded.source,
                "updated_at": func.now(),
            },
            where=or_(
                not_(stmt.excluded.source.startswith("seed_", autoescape=True)),
                RentalMetricORM.source.startswith("seed_", autoescape=True),
            ),
        ).returning(RentalMetricORM.id)
        upserted = len(self._session.execute(upsert_stmt).scalars().all())
        skipped += len(payload) - upserted
        return upserted, skipped

    def upsert_crime_metrics(
        self,
        records: Sequence[CrimeMetricRecord],
        suburb_ids: Mapping[str, int],
    ) -> tuple[int, int]:
        """Idempotently upsert crime metrics; returns (upserted_count, skipped_count)."""
        payload: list[dict[str, object]] = []
        skipped = 0

        for record in records:
            suburb_id = suburb_ids.get(record.suburb_name_normalized)
            if suburb_id is None:
                skipped += 1
                continue
            payload.append(
                {
                    "suburb_id": suburb_id,
                    "year": record.year,
                    "total_incidents": record.total_incidents,
                    "rate_per_100k": record.rate_per_100k,
                    "violent_rate_per_100k": record.violent_rate_per_100k,
                    "property_rate_per_100k": record.property_rate_per_100k,
                    "source": record.source,
                }
            )

        if not payload:
            return 0, skipped

        stmt = pg_insert(CrimeMetricORM).values(payload)
        upsert_stmt = stmt.on_conflict_do_update(
            constraint="uq_crime_metrics_suburb_year",
            set_={
                "total_incidents": stmt.excluded.total_incidents,
                "rate_per_100k": stmt.excluded.rate_per_100k,
                "violent_rate_per_100k": stmt.excluded.violent_rate_per_100k,
                "property_rate_per_100k": stmt.excluded.property_rate_per_100k,
                "source": stmt.excluded.source,
                "updated_at": func.now(),
            },
            where=or_(
                not_(stmt.excluded.source.startswith("seed_", autoescape=True)),
                CrimeMetricORM.source.startswith("seed_", autoescape=True),
            ),
        ).returning(CrimeMetricORM.id)
        upserted = len(self._session.execute(upsert_stmt).scalars().all())
        skipped += len(payload) - upserted
        return upserted, skipped

    def record_ingestion_run(
        self,
        *,
        source_name: str,
        status: str,
        rows_processed: int,
        rows_upserted: int,
        rows_skipped: int,
        warnings: Sequence[str],
        started_at: datetime,
        finished_at: datetime | None,
    ) -> IngestionRunORM:
        """Persist an ingestion audit log entry."""
        run = IngestionRunORM(
            source_name=source_name,
            status=status,
            rows_processed=rows_processed,
            rows_upserted=rows_upserted,
            rows_skipped=rows_skipped,
            warnings=list(warnings),
            started_at=started_at,
            finished_at=finished_at,
        )
        self._session.add(run)
        self._session.flush()
        return run

    def get_by_name(self, name_normalized: str) -> SuburbORM | None:
        """Fetch a single suburb by its normalized name."""
        return self._session.scalar(
            select(SuburbORM).where(SuburbORM.name_normalized == name_normalized)
        )

    def list_suburbs(
        self,
        *,
        region: str | None = None,
        max_commute_mins: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[SuburbORM], int]:
        """List suburbs with optional region/commute filters and deterministic ordering."""
        filters = []
        if region is not None and region.strip():
            filters.append(func.lower(SuburbORM.region) == region.strip().lower())
        if max_commute_mins is not None:
            filters.append(SuburbORM.cbd_commute_mins <= max_commute_mins)

        count_stmt = select(func.count(SuburbORM.id)).where(*filters)
        total = self._session.scalar(count_stmt) or 0

        items_stmt = (
            select(SuburbORM)
            .where(*filters)
            .order_by(SuburbORM.name_normalized.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list(self._session.scalars(items_stmt).all())
        return items, total

    def get_by_slug_with_metrics(self, slug: str) -> SuburbORM | None:
        """Fetch a single suburb by slug with rental and crime metrics eagerly loaded."""
        stmt = (
            select(SuburbORM)
            .options(
                selectinload(SuburbORM.rental_metrics),
                selectinload(SuburbORM.crime_metrics),
            )
            .where(SuburbORM.slug == slug.strip().lower())
        )
        return self._session.scalar(stmt)

    def count_summary(self) -> dict[str, int]:
        """Return table row counts across all Phase 1 tables."""
        return {
            "suburbs": self._session.scalar(select(func.count(SuburbORM.id))) or 0,
            "rental_metrics": self._session.scalar(select(func.count(RentalMetricORM.id))) or 0,
            "crime_metrics": self._session.scalar(select(func.count(CrimeMetricORM.id))) or 0,
            "ingestion_runs": self._session.scalar(select(func.count(IngestionRunORM.id))) or 0,
        }
