"""Initialize the SQLite prediction-history database.

Run once (or when the database file needs resetting) to create the schema
and indexes. Idempotent — runs safely if the database already exists.
"""

from __future__ import annotations

from src.database import Database

DB_PATH = "data/prediction_history.db"


def main() -> int:
    db = Database(str(DB_PATH))
    db.initialize()
    print(f"Database initialized: {DB_PATH}")
    print(f"Schema: prediction_history table with 16 columns + indexes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())