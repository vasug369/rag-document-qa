"""Apply SQL migrations in order, once each.

Deliberately tiny: files in ``migrations/`` are applied in name order inside a
transaction each, and recorded in ``schema_migrations``. Runs as the schema
owner, never as rag_app.
"""

from __future__ import annotations

import logging
from pathlib import Path

import psycopg

from ..config import PROJECT_ROOT

log = logging.getLogger(__name__)

MIGRATIONS_DIR = PROJECT_ROOT / "migrations"


def pending(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> list[Path]:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
    return [p for p in sorted(directory.glob("*.sql")) if p.name not in done]


def migrate(admin_dsn: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        for path in pending(conn, directory):
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
            log.info("applied %s", path.name)
            applied.append(path.name)
    return applied
