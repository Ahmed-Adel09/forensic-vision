"""SQLite WAL-enabled SQLAlchemy engine and session management."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import Request
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for all Forensic Vision ORM models."""


def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    """Enable SQLite Write-Ahead Logging (WAL) and integrity pragmas per connection."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=30000")
    finally:
        cursor.close()


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for thread-safe SQLite WAL operation."""
    connect_args: dict[str, Any] = {}
    is_sqlite = database_url.startswith("sqlite")

    if is_sqlite:
        connect_args = {"check_same_thread": False, "timeout": 30}
        # Ensure parent directory exists for file-backed SQLite URLs
        if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
            db_path = Path(database_url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=True,
    )

    if is_sqlite:
        event.listen(engine, "connect", _configure_sqlite_pragmas)

    return engine


class DatabaseManager:
    """Container holding the SQLAlchemy engine and session factory for an app instance."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.engine = create_db_engine(database_url)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )

    def init_db(self) -> None:
        """Create all tables if they do not already exist and apply safe additive migrations."""
        # Import models so metadata is populated before create_all
        import app.db.models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        self._apply_additive_migrations()

    def _apply_additive_migrations(self) -> None:
        """Idempotently add new nullable/defaulted columns to pre-existing SQLite databases."""
        if not self.database_url.startswith("sqlite"):
            return

        migrations: dict[str, list[tuple[str, str]]] = {
            "cases": [
                ("min_scan_dimension", "INTEGER NOT NULL DEFAULT 0"),
                ("stage2_active", "BOOLEAN NOT NULL DEFAULT 0"),
                ("stage2_model_sha256", "VARCHAR(64)"),
            ],
            "evidence_items": [
                ("image_width", "INTEGER"),
                ("image_height", "INTEGER"),
                ("has_alpha", "BOOLEAN NOT NULL DEFAULT 0"),
                ("dhash", "VARCHAR(16)"),
                ("cluster_id", "VARCHAR(64)"),
            ],
        }
        indexes: list[str] = [
            "CREATE INDEX IF NOT EXISTS ix_evidence_items_dhash ON evidence_items (dhash)",
            "CREATE INDEX IF NOT EXISTS ix_evidence_items_cluster_id ON evidence_items (cluster_id)",
        ]
        with self.engine.begin() as conn:
            for table_name, columns in migrations.items():
                existing = {
                    row[1]
                    for row in conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
                }
                for col_name, col_ddl in columns:
                    if col_name not in existing:
                        conn.execute(
                            text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")
                        )
            for idx_sql in indexes:
                conn.execute(text(idx_sql))

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Context manager for background workers and transactional units of work."""
        session = self.SessionLocal()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """Close all pooled connections cleanly."""
        self.engine.dispose()


def get_db(request: Request) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db_manager: DatabaseManager = request.app.state.db_manager
    session = db_manager.SessionLocal()
    try:
        yield session
    finally:
        session.close()
