"""SQLAlchemy ORM models for Melbourne suburbs, metrics, and ingestion runs."""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.repositories.db import Base


class SuburbORM(Base):
    """Canonical Melbourne suburb master table."""

    __tablename__ = "suburbs"
    __table_args__ = (
        CheckConstraint("population > 0", name="ck_suburbs_population_positive"),
        CheckConstraint("cbd_distance_km >= 0", name="ck_suburbs_cbd_distance_non_negative"),
        CheckConstraint("cbd_commute_mins >= 0", name="ck_suburbs_cbd_commute_non_negative"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    name_normalized: Mapped[str] = mapped_column(
        String(100), unique=True, nullable=False, index=True
    )
    postcode: Mapped[str] = mapped_column(String(4), nullable=False, index=True)
    state: Mapped[str] = mapped_column(String(3), nullable=False, server_default="VIC")
    lga: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    region: Mapped[str] = mapped_column(String(50), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    population: Mapped[int] = mapped_column(Integer, nullable=False)
    cbd_distance_km: Mapped[float] = mapped_column(Float, nullable=False)
    cbd_commute_mins: Mapped[int] = mapped_column(Integer, nullable=False)
    transit_modes: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    rental_metrics: Mapped[list["RentalMetricORM"]] = relationship(
        back_populates="suburb", cascade="all, delete-orphan"
    )
    crime_metrics: Mapped[list["CrimeMetricORM"]] = relationship(
        back_populates="suburb", cascade="all, delete-orphan"
    )


class RentalMetricORM(Base):
    """Quarterly median weekly rent metrics per suburb and property type."""

    __tablename__ = "rental_metrics"
    __table_args__ = (
        UniqueConstraint(
            "suburb_id",
            "property_type",
            "period",
            name="uq_rental_metrics_suburb_type_period",
        ),
        CheckConstraint("median_weekly_rent > 0", name="ck_rental_metrics_rent_positive"),
        CheckConstraint(
            "sample_count IS NULL OR sample_count >= 0",
            name="ck_rental_metrics_sample_non_negative",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    suburb_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("suburbs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    property_type: Mapped[str] = mapped_column(String(20), nullable=False)
    period: Mapped[str] = mapped_column(String(10), nullable=False)
    median_weekly_rent: Mapped[int] = mapped_column(Integer, nullable=False)
    sample_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    annual_change_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(50), nullable=False, server_default="dffh")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    suburb: Mapped[SuburbORM] = relationship(back_populates="rental_metrics")


class CrimeMetricORM(Base):
    """Annual crime statistics per suburb."""

    __tablename__ = "crime_metrics"
    __table_args__ = (
        UniqueConstraint("suburb_id", "year", name="uq_crime_metrics_suburb_year"),
        CheckConstraint("year >= 2000", name="ck_crime_metrics_year_min"),
        CheckConstraint("total_incidents >= 0", name="ck_crime_metrics_incidents_non_negative"),
        CheckConstraint("rate_per_100k >= 0", name="ck_crime_metrics_rate_non_negative"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    suburb_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("suburbs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    total_incidents: Mapped[int] = mapped_column(Integer, nullable=False)
    rate_per_100k: Mapped[float] = mapped_column(Float, nullable=False)
    violent_rate_per_100k: Mapped[float | None] = mapped_column(Float, nullable=True)
    property_rate_per_100k: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(50), nullable=False, server_default="csa")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    suburb: Mapped[SuburbORM] = relationship(back_populates="crime_metrics")


class IngestionRunORM(Base):
    """Audit log of data pipeline ingestion runs."""

    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    rows_processed: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_upserted: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_skipped: Mapped[int] = mapped_column(Integer, nullable=False)
    warnings: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ApiKeyORM(Base):
    """Hashed API keys and per-client token-bucket rate limit configuration."""

    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint(
            "rate_limit_capacity > 0",
            name="ck_api_keys_rate_limit_capacity_positive",
        ),
        CheckConstraint(
            "rate_limit_refill_per_sec > 0",
            name="ck_api_keys_rate_limit_refill_positive",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    rate_limit_capacity: Mapped[int] = mapped_column(Integer, nullable=False, server_default="20")
    rate_limit_refill_per_sec: Mapped[float] = mapped_column(
        Float, nullable=False, server_default="0.5"
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SuburbDocumentORM(Base):
    """Qualitative suburb guide chunks indexed for pgvector + full-text hybrid search."""

    __tablename__ = "suburb_documents"
    __table_args__ = (
        UniqueConstraint(
            "suburb_id",
            "chunk_index",
            "embedding_model",
            name="uq_suburb_documents_suburb_chunk_model",
        ),
        CheckConstraint("chunk_index >= 0", name="ck_suburb_documents_chunk_non_negative"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    suburb_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("suburbs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(1024), nullable=False)
    search_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))",
            persisted=True,
        ),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
