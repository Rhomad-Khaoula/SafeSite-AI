"""Lazy SQLAlchemy engine/session helpers for the future PostgreSQL phase."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import DATABASE_URL

_engine = None
_session_factory = None


def get_session_factory() -> sessionmaker[Session]:
    global _engine, _session_factory
    if _session_factory is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=5)
        _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _session_factory


def reset_engine_for_tests() -> None:
    """Clear the cached factory so tests can safely point at an isolated database."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
