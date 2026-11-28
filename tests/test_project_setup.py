"""Phase 1 tests: configuration, logging, dependencies, and the app shell."""

from __future__ import annotations

import importlib
import py_compile
from pathlib import Path

from app import config
from src.logging_config import configure_logging

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_required_phase_one_files_exist() -> None:
    required = (
        "app/__init__.py",
        "app/config.py",
        "app/streamlit_app.py",
        "app/ui_components.py",
        "src/__init__.py",
        "src/logging_config.py",
        "data/README.md",
        "tests/__init__.py",
        "requirements.txt",
        "README.md",
        ".gitignore",
        ".streamlit/config.toml",
        "run_app.bat",
    )
    missing = [relative for relative in required if not (PROJECT_ROOT / relative).exists()]
    assert not missing, f"Missing required Phase 1 files: {missing}"


def test_runtime_directories_can_be_created() -> None:
    config.ensure_runtime_directories()
    for directory in config.RUNTIME_DIRECTORIES:
        assert directory.is_dir(), f"Missing runtime directory: {directory}"


def test_risk_thresholds_are_ordered_and_documented_as_application_defaults() -> None:
    thresholds = config.RISK_THRESHOLDS
    assert 0 < thresholds["moderate_min"] < thresholds["high_min"]
    assert thresholds["high_min"] < thresholds["critical_min"] < 1
    assert config.RISK_LEVELS == ("Low", "Moderate", "High", "Critical")
    assert config.HEALTH_STATUSES == ("Normal", "Watch", "Warning", "Critical")


def test_dataset_columns_are_unique_and_identifiers_are_separate() -> None:
    assert len(config.EXPECTED_DATASET_COLUMNS) == len(set(config.EXPECTED_DATASET_COLUMNS))
    assert config.TARGET_COLUMN == "Machine failure"
    assert config.IDENTIFIER_COLUMNS == ("UDI", "Product ID")
    for column in config.IDENTIFIER_COLUMNS:
        assert column not in config.INPUT_FEATURE_COLUMNS
    for mode in config.FAILURE_MODE_COLUMNS:
        assert mode not in config.INPUT_FEATURE_COLUMNS


def test_entrypoint_compiles() -> None:
    entrypoint = PROJECT_ROOT / "app" / "streamlit_app.py"
    py_compile.compile(str(entrypoint), doraise=True)


def test_logging_setup_is_idempotent() -> None:
    logger = configure_logging("INFO")
    handler_count = len(logger.handlers)
    assert handler_count >= 1
    assert configure_logging("INFO") is logger
    assert len(logger.handlers) == handler_count
    assert config.LOG_FILE.exists()

    message = "phase-one-logging-smoke-test"
    logger.info(message)
    for handler in logger.handlers:
        handler.flush()
    assert message in config.LOG_FILE.read_text(encoding="utf-8")


def test_core_dependencies_import() -> None:
    for module in ("streamlit", "pandas", "numpy", "sklearn", "plotly", "joblib"):
        importlib.import_module(module)


def test_streamlit_shell_runs_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(PROJECT_ROOT / "app" / "streamlit_app.py"),
        default_timeout=30,
    )
    app.run()
    assert not app.exception, f"Streamlit shell raised: {app.exception}"
    assert not app.error, f"Streamlit shell rendered an error: {[item.value for item in app.error]}"
    rendered_markdown = "\n".join(str(element.value) for element in app.markdown)
    assert "Machine health, with clear next steps" in rendered_markdown
