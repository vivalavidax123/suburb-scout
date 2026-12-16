"""SQLAlchemy engine, declarative base, and session factory."""

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for all ORM models."""


def create_db_engine(database_url: str) -> Engine:
    """Create a PostgreSQL engine with Lambda-safe small connection pool limits."""
    return create_engine(
        database_url,
        pool_size=2,
        max_overflow=2,
        pool_pre_ping=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a session factory bound to the given SQLAlchemy engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
