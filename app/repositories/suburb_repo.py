"""Repository implementing idempotent PostgreSQL upserts and suburb lookups."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from sqlalchemy import Integer, Subquery, case, cast, func, literal, not_, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, selectinload

from app.domain.agent import SuburbSearchRow
from app.domain.models import CrimeMetricRecord, PropertyType, RentalMetricRecord, SuburbRecord
from app.domain.normalization import normalize_suburb_name, slugify_suburb
from app.repositories.orm import CrimeMetricORM, IngestionRunORM, RentalMetricORM, SuburbORM

RENT_BASIS_REPORTED = "reported"
RENT_BASIS_DERIVED = "derived_median_of_property_type_medians"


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

    @staticmethod
    def _row_to_search_record(
        suburb: SuburbORM,
        property_type: str | None,
        median_weekly_rent: int | None,
        rent_period: str | None,
        rent_basis: str | None,
        crime_rate_per_100k: float | None,
        crime_year: int | None,
    ) -> SuburbSearchRow:
        return SuburbSearchRow(
            slug=suburb.slug,
            name=suburb.name,
            postcode=suburb.postcode,
            state=suburb.state,
            lga=suburb.lga,
            region=suburb.region,
            latitude=suburb.latitude,
            longitude=suburb.longitude,
            population=suburb.population,
            cbd_distance_km=suburb.cbd_distance_km,
            cbd_commute_mins=suburb.cbd_commute_mins,
            transit_modes=tuple(suburb.transit_modes),
            description=suburb.description,
            property_type=property_type,
            median_weekly_rent=median_weekly_rent,
            rent_period=rent_period,
            rent_basis=rent_basis,
            crime_rate_per_100k=crime_rate_per_100k,
            crime_year=crime_year,
        )

    @staticmethod
    def _latest_rent_subquery(property_type: PropertyType) -> Subquery:
        """Latest rent per suburb.

        ``all`` uses the reported all-properties median from the suburb's latest quarter,
        or else the median of that quarter's per-property-type medians.
        """
        if property_type is not PropertyType.ALL:
            return (
                select(
                    RentalMetricORM.suburb_id.label("suburb_id"),
                    RentalMetricORM.property_type.label("property_type"),
                    RentalMetricORM.median_weekly_rent.label("median_weekly_rent"),
                    RentalMetricORM.period.label("rent_period"),
                    literal(RENT_BASIS_REPORTED).label("rent_basis"),
                )
                .where(RentalMetricORM.property_type == property_type.value)
                .distinct(RentalMetricORM.suburb_id)
                .order_by(RentalMetricORM.suburb_id, RentalMetricORM.period.desc())
                .subquery()
            )

        ranked = select(
            RentalMetricORM.suburb_id,
            RentalMetricORM.property_type,
            RentalMetricORM.median_weekly_rent,
            RentalMetricORM.period,
            func.rank()
            .over(
                partition_by=RentalMetricORM.suburb_id,
                order_by=RentalMetricORM.period.desc(),
            )
            .label("period_rank"),
        ).subquery()
        reported = func.max(ranked.c.median_weekly_rent).filter(
            ranked.c.property_type == PropertyType.ALL.value
        )
        derived = func.percentile_cont(0.5).within_group(ranked.c.median_weekly_rent)
        return (
            select(
                ranked.c.suburb_id.label("suburb_id"),
                literal(PropertyType.ALL.value).label("property_type"),
                cast(func.coalesce(reported, derived), Integer).label("median_weekly_rent"),
                func.max(ranked.c.period).label("rent_period"),
                case(
                    (reported.is_not(None), RENT_BASIS_REPORTED),
                    else_=RENT_BASIS_DERIVED,
                ).label("rent_basis"),
            )
            .where(ranked.c.period_rank == 1)
            .group_by(ranked.c.suburb_id)
            .subquery()
        )

    def search_suburbs(
        self,
        *,
        property_type: PropertyType = PropertyType.ONE_BR_FLAT,
        max_weekly_rent: int | None = None,
        max_commute_mins: int | None = None,
        max_crime_rate_per_100k: float | None = None,
        region: str | None = None,
        require_rail_or_tram: bool = False,
        limit: int = 10,
    ) -> list[SuburbSearchRow]:
        """Parameterized SQL search joining latest rent and crime metrics per suburb."""
        latest_rent = self._latest_rent_subquery(property_type)
        latest_crime = (
            select(
                CrimeMetricORM.suburb_id.label("suburb_id"),
                CrimeMetricORM.rate_per_100k.label("crime_rate_per_100k"),
                CrimeMetricORM.year.label("crime_year"),
            )
            .distinct(CrimeMetricORM.suburb_id)
            .order_by(CrimeMetricORM.suburb_id, CrimeMetricORM.year.desc())
            .subquery()
        )
        stmt = (
            select(
                SuburbORM,
                latest_rent.c.property_type,
                latest_rent.c.median_weekly_rent,
                latest_rent.c.rent_period,
                latest_rent.c.rent_basis,
                latest_crime.c.crime_rate_per_100k,
                latest_crime.c.crime_year,
            )
            .outerjoin(latest_rent, SuburbORM.id == latest_rent.c.suburb_id)
            .outerjoin(latest_crime, SuburbORM.id == latest_crime.c.suburb_id)
        )

        if max_weekly_rent is not None:
            stmt = stmt.where(latest_rent.c.median_weekly_rent <= max_weekly_rent)
        if max_commute_mins is not None:
            stmt = stmt.where(SuburbORM.cbd_commute_mins <= max_commute_mins)
        if max_crime_rate_per_100k is not None:
            stmt = stmt.where(latest_crime.c.crime_rate_per_100k <= max_crime_rate_per_100k)
        if region is not None and region.strip():
            stmt = stmt.where(func.lower(SuburbORM.region) == region.strip().lower())
        if require_rail_or_tram:
            stmt = stmt.where(
                or_(
                    SuburbORM.transit_modes.contains(["train"]),
                    SuburbORM.transit_modes.contains(["tram"]),
                )
            )

        stmt = stmt.order_by(
            latest_rent.c.median_weekly_rent.asc().nulls_last(),
            SuburbORM.name_normalized.asc(),
        ).limit(limit)

        rows = self._session.execute(stmt).all()
        return [
            self._row_to_search_record(suburb, prop, rent, period, basis, crime_rate, crime_year)
            for suburb, prop, rent, period, basis, crime_rate, crime_year in rows
        ]

    def find_suburb_with_latest_metrics(
        self,
        query: str,
        *,
        property_type: PropertyType = PropertyType.ONE_BR_FLAT,
    ) -> SuburbSearchRow | None:
        """Resolve a suburb by normalized name or slug with latest rent and crime metrics."""
        normalized = normalize_suburb_name(query)
        if not normalized:
            return None
        slug = slugify_suburb(query)

        latest_rent = self._latest_rent_subquery(property_type)
        latest_crime = (
            select(
                CrimeMetricORM.suburb_id.label("suburb_id"),
                CrimeMetricORM.rate_per_100k.label("crime_rate_per_100k"),
                CrimeMetricORM.year.label("crime_year"),
            )
            .distinct(CrimeMetricORM.suburb_id)
            .order_by(CrimeMetricORM.suburb_id, CrimeMetricORM.year.desc())
            .subquery()
        )
        stmt = (
            select(
                SuburbORM,
                latest_rent.c.property_type,
                latest_rent.c.median_weekly_rent,
                latest_rent.c.rent_period,
                latest_rent.c.rent_basis,
                latest_crime.c.crime_rate_per_100k,
                latest_crime.c.crime_year,
            )
            .outerjoin(latest_rent, SuburbORM.id == latest_rent.c.suburb_id)
            .outerjoin(latest_crime, SuburbORM.id == latest_crime.c.suburb_id)
            .where(or_(SuburbORM.name_normalized == normalized, SuburbORM.slug == slug))
            .limit(1)
        )
        row = self._session.execute(stmt).first()
        if row is None:
            return None
        suburb, prop, rent, period, basis, crime_rate, crime_year = row
        return self._row_to_search_record(suburb, prop, rent, period, basis, crime_rate, crime_year)

    def find_suburbs_by_ids_with_latest_metrics(
        self,
        suburb_ids: Sequence[int],
        *,
        property_type: PropertyType = PropertyType.ONE_BR_FLAT,
    ) -> dict[int, SuburbSearchRow]:
        """Fetch suburbs by primary keys joined with latest rent and crime metrics."""
        if not suburb_ids:
            return {}

        latest_rent = self._latest_rent_subquery(property_type)
        latest_crime = (
            select(
                CrimeMetricORM.suburb_id.label("suburb_id"),
                CrimeMetricORM.rate_per_100k.label("crime_rate_per_100k"),
                CrimeMetricORM.year.label("crime_year"),
            )
            .distinct(CrimeMetricORM.suburb_id)
            .order_by(CrimeMetricORM.suburb_id, CrimeMetricORM.year.desc())
            .subquery()
        )
        stmt = (
            select(
                SuburbORM,
                latest_rent.c.property_type,
                latest_rent.c.median_weekly_rent,
                latest_rent.c.rent_period,
                latest_rent.c.rent_basis,
                latest_crime.c.crime_rate_per_100k,
                latest_crime.c.crime_year,
            )
            .outerjoin(latest_rent, SuburbORM.id == latest_rent.c.suburb_id)
            .outerjoin(latest_crime, SuburbORM.id == latest_crime.c.suburb_id)
            .where(SuburbORM.id.in_(list(suburb_ids)))
        )
        rows = self._session.execute(stmt).all()
        return {
            suburb.id: self._row_to_search_record(
                suburb, prop, rent, period, basis, crime_rate, crime_year
            )
            for suburb, prop, rent, period, basis, crime_rate, crime_year in rows
        }

    def count_summary(self) -> dict[str, int]:
        """Return table row counts across all Phase 1 tables."""
        return {
            "suburbs": self._session.scalar(select(func.count(SuburbORM.id))) or 0,
            "rental_metrics": self._session.scalar(select(func.count(RentalMetricORM.id))) or 0,
            "crime_metrics": self._session.scalar(select(func.count(CrimeMetricORM.id))) or 0,
            "ingestion_runs": self._session.scalar(select(func.count(IngestionRunORM.id))) or 0,
        }
