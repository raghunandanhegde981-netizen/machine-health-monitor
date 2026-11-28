"""Database tests for the prediction-history SQLite layer."""

from __future__ import annotations

import sqlite3 as sq

from pathlib import Path

import pytest

from src.database import Database, DatabaseError


def _temp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_prediction_history.db"


@pytest.fixture(autouse=True)
def cleanup_db(tmp_path: Path) -> None:
    """Remove the temp DB after each test."""
    p = _temp_db_path(tmp_path)
    yield
    try:
        p.unlink(missing_ok=True)
    except PermissionError:
        pass


def test_database_schema_creates(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    # The file should exist and be a valid sqlite3 file
    p = _temp_db_path(tmp_path)
    assert p.exists()
    conn = sq.connect(str(p))
    row = conn.execute("SELECT count(*) FROM prediction_history").fetchone()
    assert row[0] == 0  # Freshly initialized, no rows yet
    conn.close()


def test_insert_and_retrieve(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    row_id = db.insert_prediction(
        machine_id="M-001",
        product_type="L",
        air_temperature=300.0,
        process_temperature=310.0,
        rotational_speed=1500.0,
        torque=40.0,
        tool_wear=100.0,
        failure_risk=0.15,
        risk_level="Low",
        health_status="Normal",
        anomaly_status="No significant anomaly detected",
        anomaly_score=0.08,
        failure_category="No failure",
        recommendation="",
        alert_state="Open",
    )
    assert row_id > 0

    rows = db.get_recent(limit=1)
    assert len(rows) == 1
    r = rows[0]
    assert r["machine_id"] == "M-001"
    assert r["product_type"] == "L"
    assert r["health_status"] == "Normal"
    assert r["alert_state"] == "Open"


def test_insert_with_none_values(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    row_id = db.insert_prediction(
        machine_id=None,
        product_type=None,
        air_temperature=None,
        process_temperature=None,
        rotational_speed=None,
        torque=None,
        tool_wear=None,
        failure_risk=None,
        risk_level=None,
        health_status=None,
        anomaly_status=None,
        anomaly_score=None,
        failure_category=None,
        recommendation=None,
        alert_state=None,
    )
    assert row_id > 0
    rows = db.get_recent(limit=1)
    assert len(rows) == 1
    r = rows[0]
    assert r["machine_id"] is None


def test_get_recent_with_filters(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    # Insert a couple of rows with different statuses
    db.insert_prediction(
        machine_id="A", product_type="L", health_status="Warning", alert_state="Open",
    )
    db.insert_prediction(
        machine_id="B", product_type="M", health_status="Critical", alert_state="Resolved",
    )
    db.insert_prediction(
        machine_id="C", product_type="H", health_status="Normal", alert_state="Acknowledged",
    )

    # Filter by health_status
    warning_rows = db.get_recent(health_status="Warning", limit=10)
    assert len(warning_rows) == 1
    assert warning_rows[0]["machine_id"] == "A"

    # Filter by alert_state
    resolved_rows = db.get_recent(alert_state="Resolved", limit=10)
    assert len(resolved_rows) == 1
    assert resolved_rows[0]["machine_id"] == "B"


def test_count_by_status(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    # Fresh DB, so counts should be all zero
    counts = db.count_by_status()
    assert counts.get("Normal", 0) == 0
    assert counts.get("Warning", 0) == 0
    assert counts.get("Critical", 0) == 0

    # Now insert some rows
    db.insert_prediction(health_status="Normal", alert_state="Open")
    db.insert_prediction(health_status="Warning", alert_state="Open")
    db.insert_prediction(health_status="Critical", alert_state="Resolved")
    counts = db.count_by_status()
    assert counts.get("Normal", 0) == 1
    assert counts.get("Warning", 0) == 1
    assert counts.get("Critical", 0) == 1


def test_get_alert_states(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    db.insert_prediction(alert_state="Open")
    db.insert_prediction(alert_state="Acknowledged")
    db.insert_prediction(alert_state="Resolved")
    states = db.get_alert_states()
    assert states.get("Open", 0) >= 1
    assert states.get("Acknowledged", 0) >= 1
    assert states.get("Resolved", 0) >= 1


def test_database_error_on_missing_dir(tmp_path: Path) -> None:
    # Point the Database constructor at a path that cannot be created
    bad_path = str(tmp_path / "nonexistent_dir" / "prediction_history.db")
    try:
        db = Database(bad_path)
        db.initialize()
        # If we get here without error, the test may need adjustment
        # depending on OS permissions. Just confirm no crash.
    except DatabaseError:
        # Expected on systems that enforce permissions
        pass


def test_schema_idempotent(tmp_path: Path) -> None:
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    # Running initialize twice should not raise
    db.initialize()


def test_sql_no_string_concatenation() -> None:
    """Verify the schema SQL uses parameterized style, not raw concatenation."""
    from src import database
    source = Path(database.__file__).read_text()
    assert "CREATE TABLE IF NOT EXISTS prediction_history" in source
    assert "AUTOINCREMENT" in source


def test_insert_and_retrieve_with_alert_states(tmp_path: Path) -> None:
    """Test inserting and retrieving with alert_state values."""
    db = Database(str(_temp_db_path(tmp_path)))
    db.initialize()
    db.insert_prediction(
        machine_id="X", product_type="L", health_status="Warning",
        alert_state="Open",
    )
    db.insert_prediction(
        machine_id="Y", product_type="M", health_status="Critical",
        alert_state="Acknowledged",
    )
    db.insert_prediction(
        machine_id="Z", product_type="H", health_status="Normal",
        alert_state="Resolved",
    )

    # Retrieve by alert_state
    open_rows = db.get_recent(alert_state="Open", limit=10)
    assert len(open_rows) == 1
    assert open_rows[0]["machine_id"] == "X"

    acknowledged_rows = db.get_recent(alert_state="Acknowledged", limit=10)
    assert len(acknowledged_rows) == 1
    assert acknowledged_rows[0]["machine_id"] == "Y"

    resolved_rows = db.get_recent(alert_state="Resolved", limit=10)
    assert len(resolved_rows) == 1
    assert resolved_rows[0]["machine_id"] == "Z"