"""Central configuration for Machine Health Monitor.

Every configurable path, application threshold, and dataset column name lives
here so training, inference, and the user interface stay consistent.

Important: the risk thresholds below are application defaults chosen for this
project. They are not universal industrial standards.
"""

from __future__ import annotations

from pathlib import Path

# Product metadata
APP_NAME = "Machine Health Monitor"
APP_TAGLINE = "Predictive maintenance decision support for industrial machines"
APP_VERSION = "0.7.0"
APP_DESCRIPTION = (
    "Estimate machine failure risk, detect unusual operating conditions, and "
    "prioritize maintenance inspections using the UCI AI4I 2020 Predictive "
    "Maintenance Dataset."
)

# Filesystem paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

DATASET_FILENAME = "ai4i2020.csv"
DATASET_PATH = RAW_DATA_DIR / DATASET_FILENAME

FAILURE_MODEL_PATH = MODELS_DIR / "failure_model.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
FEATURE_METADATA_PATH = MODELS_DIR / "feature_metadata.json"
MODEL_METRICS_PATH = REPORTS_DIR / "model_metrics.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
DATABASE_PATH = DATA_DIR / "prediction_history.db"

RUNTIME_DIRECTORIES = (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
)

# Logging
APP_LOGGER_NAME = "machine_health_monitor"
LOG_FILE = LOGS_DIR / "app.log"
LOG_LEVEL = "INFO"

# Reproducibility
RANDOM_SEED = 42

# Application risk bands (fractions of estimated failure risk).
# Low: < 0.20, Moderate: 0.20-<0.50, High: 0.50-<0.75, Critical: >= 0.75.
RISK_THRESHOLDS: dict[str, float] = {
    "moderate_min": 0.20,
    "high_min": 0.50,
    "critical_min": 0.75,
}
RISK_LEVELS = ("Low", "Moderate", "High", "Critical")
HEALTH_STATUSES = ("Normal", "Watch", "Warning", "Critical")

# AI4I 2020 dataset columns
IDENTIFIER_COLUMNS = ("UDI", "Product ID")
CATEGORICAL_FEATURE_COLUMNS = ("Type",)
NUMERICAL_FEATURE_COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
INPUT_FEATURE_COLUMNS = CATEGORICAL_FEATURE_COLUMNS + NUMERICAL_FEATURE_COLUMNS
TARGET_COLUMN = "Machine failure"
FAILURE_MODE_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")
EXPECTED_DATASET_COLUMNS = (
    IDENTIFIER_COLUMNS
    + INPUT_FEATURE_COLUMNS
    + (TARGET_COLUMN,)
    + FAILURE_MODE_COLUMNS
)
PRODUCT_TYPES = ("L", "M", "H")
PRODUCT_TYPE_LABELS = {
    "L": "Low quality variant",
    "M": "Medium quality variant",
    "H": "High quality variant",
}


def ensure_runtime_directories() -> None:
    """Create the writable runtime folders used by the application."""
    for directory in RUNTIME_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
