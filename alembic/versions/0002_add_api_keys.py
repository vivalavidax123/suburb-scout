"""Add api_keys table for hashed API key authentication and per-key rate limits.

Revision ID: 0002_add_api_keys
Revises: 0001_initial_suburb_schema
Create Date: 2026-12-27
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_add_api_keys"
down_revision: str | Sequence[str] | None = "0001_initial_suburb_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "api_keys",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("key_prefix", sa.String(length=16), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column(
            "rate_limit_capacity",
            sa.Integer(),
            server_default="20",
            nullable=False,
        ),
        sa.Column(
            "rate_limit_refill_per_sec",
            sa.Float(),
            server_default="0.5",
            nullable=False,
        ),
        sa.Column(
            "is_active",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "rate_limit_capacity > 0",
            name="ck_api_keys_rate_limit_capacity_positive",
        ),
        sa.CheckConstraint(
            "rate_limit_refill_per_sec > 0",
            name="ck_api_keys_rate_limit_refill_positive",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_api_keys_key_prefix", "api_keys", ["key_prefix"], unique=False)
    op.create_index("ix_api_keys_key_hash", "api_keys", ["key_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_api_keys_key_hash", table_name="api_keys")
    op.drop_index("ix_api_keys_key_prefix", table_name="api_keys")
    op.drop_table("api_keys")
