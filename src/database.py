"""SQLite database service for prediction and alert history.

Provides parameterized queries, safe insert/retrieve operations, and
alert-state management (Open, Acknowledged, Resolved). The database
initializes automatically on first use and is never opened with raw
SQL string concatenation.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from app import config

LOGGER = logging.getLogger(config.APP_LOGGER_NAME)

# Fixed schema SQL — never constructed by string concatenation.
_SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    machine_id TEXT,
    product_type TEXT,
    air_temperature REAL,
    process_temperature REAL,
    rotational_speed REAL,
    torque REAL,
    tool_wear REAL,
    failure_risk REAL,
    risk_level TEXT,
    health_status TEXT,
    anomaly_status TEXT,
    anomaly_score REAL,
    failure_category TEXT,
    recommendation TEXT,
    alert_state TEXT
);CREATE INDEX IF NOT EXISTS idx_created_at ON prediction_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_health_status ON prediction_history(health_status);
CREATE INDEX IF NOT EXISTS idx_risk_level ON prediction_history(risk_level);
"""


class DatabaseError(Exception):
    """Base class for actionable database errors."""
    pass


class Database:
    """Database wrapper — each instance owns its own connection.

    In the app a single shared instance is created at module load time,
    but tests can create independent instances with unique paths.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._conn: Optional[sqlite3.Connection] = None
        self._path = Path(db_path) if db_path else config.DATABASE_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False

    def initialize(self) -> None:
        """Create the schema and indexes if they do not already exist."""
        if self._initialized:
            return
        try:
            self._conn = sqlite3.connect(str(self._path))
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
            self._initialized = True
            LOGGER.info("Database initialized: %s", self._path)
        except OSError as exc:
            LOGGER.warning("Could not initialize database at %s: %s", self._path, exc)
            raise DatabaseError(
                f"Could not initialize database at {config.DATABASE_PATH}. "
                "Check folder permissions and free disk space."
            ) from exc

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
            self._initialized = False

    COLUMNS = (
        "created_at, machine_id, product_type, air_temperature, "
        "process_temperature, rotational_speed, torque, tool_wear, "
        "failure_risk, risk_level, health_status, anomaly_status, "
        "anomaly_score, failure_category, recommendation, alert_state"
    )

    PARAM_KEYS = (
        "machine_id", "product_type", "air_temperature",
        "process_temperature", "rotational_speed", "torque",
        "tool_wear", "failure_risk", "risk_level",
        "health_status", "anomaly_status", "anomaly_score",
        "failure_category", "recommendation", "alert_state",
    )

    def _build_insert_sql(self, now: str, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        """Build a parameterized INSERT statement and its params."""
        cols = self.COLUMNS
        placeholders = ", ".join(
            [":created_at"] + [f":{k}" for k in self.PARAM_KEYS]
        )
        sql = f"INSERT INTO prediction_history ({cols}) VALUES ({placeholders})"
        params: dict[str, Any] = {"created_at": now}
        for key in self.PARAM_KEYS:
            params[key] = kwargs[key]
        return sql, params

    def insert_prediction(
        self,
        *,
        machine_id: Optional[str] = None,
        product_type: Optional[str] = None,
        air_temperature: Optional[float] = None,
        process_temperature: Optional[float] = None,
        rotational_speed: Optional[float] = None,
        torque: Optional[float] = None,
        tool_wear: Optional[float] = None,
        failure_risk: Optional[float] = None,
        risk_level: Optional[str] = None,
        health_status: Optional[str] = None,
        anomaly_status: Optional[str] = None,
        anomaly_score: Optional[float] = None,
        failure_category: Optional[str] = None,
        recommendation: Optional[str] = None,
        alert_state: Optional[str] = None,
    ) -> int:
        """Insert a single prediction record and return the auto-generated row ID."""
        if self._conn is None:
            self.initialize()
        now = _now_iso()
        sql, params = self._build_insert_sql(now,
            machine_id=machine_id,
            product_type=product_type,
            air_temperature=air_temperature,
            process_temperature=process_temperature,
            rotational_speed=rotational_speed,
            torque=torque,
            tool_wear=tool_wear,
            failure_risk=failure_risk,
            risk_level=risk_level,
            health_status=health_status,
            anomaly_status=anomaly_status,
            anomaly_score=anomaly_score,
            failure_category=failure_category,
            recommendation=recommendation,
            alert_state=alert_state,
        )
        try:
            cursor = self._conn.execute(sql, params)
            self._conn.commit()
            return cursor.lastrowid
        except sqlite3.Error as exc:
            LOGGER.exception("Database insert failed")
            raise DatabaseError(
                f"Could not store assessment in the local history database."
            ) from exc

    # ------------------------------------------------------------------
    # Parameterized queries for retrieval
    # ------------------------------------------------------------------

    def get_recent(
        self,
        *,
        limit: int = 50,
        health_status: Optional[str] = None,
        risk_level: Optional[str] = None,
        alert_state: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return recent rows, optionally filtered by status/alert state."""
        if self._conn is None:
            self.initialize()
        conditions: list[str] = []
        params: dict[str, Any] = {}
        if health_status is not None:
            conditions.append("health_status = :hs")
            params["hs"] = health_status
        if risk_level is not None:
            conditions.append("risk_level = :rl")
            params["rl"] = risk_level
        if alert_state is not None:
            conditions.append("alert_state = :as")
            params["as"] = alert_state
        where_clause = (" AND " + " AND ".join(conditions)) if conditions else ""
        sql = (
            "SELECT id, created_at, machine_id, product_type, air_temperature, "
            "process_temperature, rotational_speed, torque, tool_wear, "
            "failure_risk, risk_level, health_status, anomaly_status, "
            "anomaly_score, failure_category, recommendation, alert_state "
            f"FROM prediction_history WHERE 1=1{where_clause} "
            "ORDER BY created_at DESC LIMIT :limit"
        )
        params["limit"] = limit
        try:
            cursor = self._conn.execute(sql, params)
            rows = cursor.fetchall()
            return [
                {
                    "id": row[0],
                    "created_at": row[1],
                    "machine_id": row[2],
                    "product_type": row[3],
                    "air_temperature": row[4],
                    "process_temperature": row[5],
                    "rotational_speed": row[6],
                    "torque": row[7],
                    "tool_wear": row[8],
                    "failure_risk": row[9],
                    "risk_level": row[10],
                    "health_status": row[11],
                    "anomaly_status": row[12],
                    "anomaly_score": row[13],
                    "failure_category": row[14],
                    "recommendation": row[15],
                    "alert_state": row[16],
                }
                for row in rows
            ]
        except sqlite3.Error as exc:
            LOGGER.exception("Database query failed")
            raise DatabaseError("Could not retrieve assessment history.") from exc

    def count_by_status(self) -> dict[str, int]:
        """Return tallies of records per health status."""
        if self._conn is None:
            self.initialize()
        try:
            cursor = self._conn.execute(
                "SELECT health_status, COUNT(*) FROM prediction_history GROUP BY health_status"
            )
            rows = cursor.fetchall()
            return {row[0] or "null": row[1] for row in rows}
        except sqlite3.Error as exc:
            LOGGER.exception("Database count failed")
            raise DatabaseError("Could not count records in history database.") from exc

    def get_alert_states(self) -> dict[str, int]:
        """Return tallies of records per alert state."""
        if self._conn is None:
            self.initialize()
        try:
            cursor = self._conn.execute(
                "SELECT alert_state, COUNT(*) FROM prediction_history GROUP BY alert_state"
            )
            rows = cursor.fetchall()
            return {row[0] or "null": row[1] for row in rows}
        except sqlite3.Error as exc:
            LOGGER.exception("Database alert-state count failed")
            raise DatabaseError("Could not retrieve alert-state counts.") from exc


def _now_iso() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())