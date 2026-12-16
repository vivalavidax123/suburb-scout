"""Initial suburb, rental, crime, and ingestion audit schema.

Revision ID: 0001_initial_suburb_schema
Revises:
Create Date: 2026-12-16
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_initial_suburb_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "suburbs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("slug", sa.String(length=100), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("name_normalized", sa.String(length=100), nullable=False),
        sa.Column("postcode", sa.String(length=4), nullable=False),
        sa.Column("state", sa.String(length=3), server_default="VIC", nullable=False),
        sa.Column("lga", sa.String(length=100), nullable=False),
        sa.Column("region", sa.String(length=50), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("population", sa.Integer(), nullable=False),
        sa.Column("cbd_distance_km", sa.Float(), nullable=False),
        sa.Column("cbd_commute_mins", sa.Integer(), nullable=False),
        sa.Column("transit_modes", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("population > 0", name="ck_suburbs_population_positive"),
        sa.CheckConstraint("cbd_distance_km >= 0", name="ck_suburbs_cbd_distance_non_negative"),
        sa.CheckConstraint("cbd_commute_mins >= 0", name="ck_suburbs_cbd_commute_non_negative"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("slug"),
    )
    op.create_index("ix_suburbs_name_normalized", "suburbs", ["name_normalized"], unique=True)
    op.create_index("ix_suburbs_postcode", "suburbs", ["postcode"], unique=False)
    op.create_index("ix_suburbs_lga", "suburbs", ["lga"], unique=False)

    op.create_table(
        "rental_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("suburb_id", sa.Integer(), nullable=False),
        sa.Column("property_type", sa.String(length=20), nullable=False),
        sa.Column("period", sa.String(length=10), nullable=False),
        sa.Column("median_weekly_rent", sa.Integer(), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=True),
        sa.Column("annual_change_pct", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=50), server_default="dffh", nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("median_weekly_rent > 0", name="ck_rental_metrics_rent_positive"),
        sa.CheckConstraint(
            "sample_count IS NULL OR sample_count >= 0",
            name="ck_rental_metrics_sample_non_negative",
        ),
        sa.ForeignKeyConstraint(["suburb_id"], ["suburbs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "suburb_id",
            "property_type",
            "period",
            name="uq_rental_metrics_suburb_type_period",
        ),
    )
    op.create_index("ix_rental_metrics_suburb_id", "rental_metrics", ["suburb_id"], unique=False)

    op.create_table(
        "crime_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("suburb_id", sa.Integer(), nullable=False),
        sa.Column("year", sa.Integer(), nullable=False),
        sa.Column("total_incidents", sa.Integer(), nullable=False),
        sa.Column("rate_per_100k", sa.Float(), nullable=False),
        sa.Column("violent_rate_per_100k", sa.Float(), nullable=True),
        sa.Column("property_rate_per_100k", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=50), server_default="csa", nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("year >= 2000", name="ck_crime_metrics_year_min"),
        sa.CheckConstraint("total_incidents >= 0", name="ck_crime_metrics_incidents_non_negative"),
        sa.CheckConstraint("rate_per_100k >= 0", name="ck_crime_metrics_rate_non_negative"),
        sa.ForeignKeyConstraint(["suburb_id"], ["suburbs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("suburb_id", "year", name="uq_crime_metrics_suburb_year"),
    )
    op.create_index("ix_crime_metrics_suburb_id", "crime_metrics", ["suburb_id"], unique=False)

    op.create_table(
        "ingestion_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_name", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("rows_processed", sa.Integer(), nullable=False),
        sa.Column("rows_upserted", sa.Integer(), nullable=False),
        sa.Column("rows_skipped", sa.Integer(), nullable=False),
        sa.Column("warnings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("ingestion_runs")
    op.drop_index("ix_crime_metrics_suburb_id", table_name="crime_metrics")
    op.drop_table("crime_metrics")
    op.drop_index("ix_rental_metrics_suburb_id", table_name="rental_metrics")
    op.drop_table("rental_metrics")
    op.drop_index("ix_suburbs_lga", table_name="suburbs")
    op.drop_index("ix_suburbs_postcode", table_name="suburbs")
    op.drop_index("ix_suburbs_name_normalized", table_name="suburbs")
    op.drop_table("suburbs")
    # The vector extension is deliberately left installed; other objects may depend on it.
