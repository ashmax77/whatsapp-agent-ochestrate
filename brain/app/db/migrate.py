"""Apply numbered SQL migrations to the local Postgres order database."""

import logging
from pathlib import Path

from app.services import clock

log = logging.getLogger("brain.migrate")

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _statements(script: str) -> list[str]:
    return [part.strip() for part in script.split(";") if part.strip()]


def apply_migrations(conn) -> list[str]:
    """Create schema_migrations and apply any pending .sql files in name order."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TEXT NOT NULL
        )
        """
    )
    applied = {
        row["version"]
        for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: list[str] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        version = path.stem
        if version in applied:
            continue
        for statement in _statements(path.read_text(encoding="utf-8")):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (%s, %s)",
            (version, clock.now().isoformat()),
        )
        newly_applied.append(version)
        log.info("Applied migration %s", version)
    return newly_applied


def main() -> None:
    from app.db.order_repo import order_repo

    order_repo.init_db()
    print("migrations applied")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
