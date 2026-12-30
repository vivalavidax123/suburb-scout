"""Add suburb_documents table with pgvector HNSW and PostgreSQL GIN FTS indexes.

Revision ID: 0003_add_suburb_documents
Revises: 0002_add_api_keys
Create Date: 2026-12-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003_add_suburb_documents"
down_revision: str | Sequence[str] | None = "0002_add_api_keys"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "suburb_documents",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("suburb_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), server_default="0", nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.String(length=100), nullable=False),
        sa.Column("embedding", Vector(1024), nullable=False),
        sa.Column(
            "search_tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))",
                persisted=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("chunk_index >= 0", name="ck_suburb_documents_chunk_non_negative"),
        sa.ForeignKeyConstraint(["suburb_id"], ["suburbs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "suburb_id",
            "chunk_index",
            "embedding_model",
            name="uq_suburb_documents_suburb_chunk_model",
        ),
    )
    op.create_index("ix_suburb_documents_suburb_id", "suburb_documents", ["suburb_id"])
    op.create_index(
        "ix_suburb_documents_search_tsv",
        "suburb_documents",
        ["search_tsv"],
        postgresql_using="gin",
    )
    op.execute(
        "CREATE INDEX ix_suburb_documents_embedding_hnsw "
        "ON suburb_documents USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.drop_index("ix_suburb_documents_embedding_hnsw", table_name="suburb_documents")
    op.drop_index("ix_suburb_documents_search_tsv", table_name="suburb_documents")
    op.drop_index("ix_suburb_documents_suburb_id", table_name="suburb_documents")
    op.drop_table("suburb_documents")
