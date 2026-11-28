"""Train and manage the Isolation Forest anomaly detector.

The Isolation Forest flags unusual combinations of machine operating parameters.
Its output is deliberately NOT described as a failure probability: it measures
how different an observation is from the bulk of normal operating patterns.

Responsibilities:
- Train Isolation Forest on validated training inputs only.
- Document contamination and threshold choices as application defaults.
- Produce anomaly scores and anomaly labels.
- Save the anomaly model separately from the failure model.
- Keep anomaly output clearly separated from the supervised failure-risk score.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app import config
from src.data_loader import DatasetError, load_dataset_with_summary
from src.preprocessing import PreprocessingPipeline, add_failure_category_column

LOGGER = logging.getLogger(config.APP_LOGGER_NAME)

# Application default contamination: expected fraction of outliers in training.
# This is a configurable product setting, not a universal industrial standard.
DEFAULT_CONTAMINATION = 0.05
ANOMALY_LABEL_NORMAL = "No significant anomaly detected"
ANOMALY_LABEL_UNUSUAL = "Unusual operating condition detected"
ANOMALY_LABEL_SEVERE = "Severe abnormality detected"

# Raw anomaly score bands relative to the trained model's decision_function.
# A more negative score means more anomalous.
# These thresholds are calibrated after fit against training scores.
ANOMALY_BAND_SEVERE_MAX = -0.10
ANOMALY_BAND_UNUSUAL_MAX = -0.02


class AnomalyError(Exception):
    """Base class for actionable anomaly-model errors."""


class MissingPreprocessingError(AnomalyError):
    """Preprocessing must be fitted before anomaly training or scoring."""


@dataclass(frozen=True)
class AnomalyResult:
    anomaly_score: float
    anomaly_label: str
    is_anomaly: bool
    decision_function: float
    band_thresholds: dict[str, float]


def _score_band(decision_value: float) -> str:
    if decision_value <= ANOMALY_BAND_SEVERE_MAX:
        return ANOMALY_LABEL_SEVERE
    if decision_value <= ANOMALY_BAND_UNUSUAL_MAX:
        return ANOMALY_LABEL_UNUSUAL
    return ANOMALY_LABEL_NORMAL


def _calibrate_bands(scores: np.ndarray) -> tuple[float, float]:
    """Choose band thresholds from training decision-function scores.

    IsolationForest.decision_function returns higher values for more normal
    samples and lower values for outliers. We calibrate severity quantiles so
    that roughly the most anomalous 5% are "severe" and the next tier are
    "unusual", relative to the contamination setting.
    """
    q_severe = float(np.quantile(scores, DEFAULT_CONTAMINATION / 2))
    q_unusual = float(np.quantile(scores, DEFAULT_CONTAMINATION))
    return q_severe, q_unusual


def train_anomaly_model(
    *,
    dataset_path: str | Path | None = None,
    preprocessing_pipeline: PreprocessingPipeline | None = None,
    contamination: float = DEFAULT_CONTAMINATION,
    random_seed: int = config.RANDOM_SEED,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train and persist the Isolation Forest anomaly detector.

    Args:
        dataset_path: Path to the validated dataset CSV. When None, uses the
            configured dataset path.
        preprocessing_pipeline: Already-fitted preprocessing pipeline. If None,
            one is fitted here from the training data.
        contamination: Expected fraction of outliers (application default).
        random_seed: Reproducibility seed.
        model_dir: Directory for model artifacts. Defaults to config.MODELS_DIR.

    Returns:
        Dictionary with metadata and the trained model/pipeline.
    """
    if not (0.0 < contamination < 0.5):
        raise AnomalyError(
            f"Contamination must be between 0 and 0.5. Received {contamination}."
        )

    model_dir = Path(model_dir) if model_dir is not None else config.MODELS_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    config.ensure_runtime_directories()

    try:
        frame, summary = load_dataset_with_summary(dataset_path)
    except DatasetError as exc:
        LOGGER.error("Dataset loading failed during anomaly training: %s", exc)
        raise

    # failure_category is informational only; anomaly detection uses inputs only.
    enriched = add_failure_category_column(frame)

    feature_columns = list(config.INPUT_FEATURE_COLUMNS)
    missing = [col for col in feature_columns if col not in enriched.columns]
    if missing:
        raise PreprocessingError(
            "Training data is missing required input columns: " + ", ".join(missing)
        )

    if preprocessing_pipeline is None:
        preprocessing_pipeline = PreprocessingPipeline()
        preprocessing_pipeline.fit(
            enriched.assign(**{config.TARGET_COLUMN: enriched[config.TARGET_COLUMN]})
        )
    elif not preprocessing_pipeline.is_fitted:
        raise MissingPreprocessingError(
            "Preprocessing pipeline must be fitted before anomaly training."
        )

    X_train = enriched[feature_columns]
    X_train_processed = preprocessing_pipeline.transform(
        X_train.assign(**{config.TARGET_COLUMN: enriched[config.TARGET_COLUMN]})
    )

    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=contamination,
        random_state=random_seed,
        n_jobs=-1,
    )
    model.fit(X_train_processed)

    decision_values = model.decision_function(X_train_processed)
    q_severe, q_unusual = _calibrate_bands(decision_values)

    anomaly_labels_train = np.where(
        decision_values <= q_severe,
        ANOMALY_LABEL_SEVERE,
        np.where(decision_values <= q_unusual, ANOMALY_LABEL_UNUSUAL, ANOMALY_LABEL_NORMAL),
    )
    anomaly_count_train = int((decision_values < 0).sum())

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "anomaly_model.joblib"
    joblib.dump(model, model_path)

    def _relative_or_absolute(path: Path) -> str:
        try:
            return str(path.relative_to(config.PROJECT_ROOT))
        except ValueError:
            return str(path)

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "model_type": "IsolationForest",
        "model_file": _relative_or_absolute(model_path),
        "trained_at_utc": trained_at,
        "random_seed": int(random_seed),
        "contamination": float(contamination),
        "dataset_source": summary.source_path,
        "dataset_records": int(summary.rows),
        "train_records": int(len(X_train)),
        "feature_columns": feature_columns,
        "encoded_feature_names": preprocessing_pipeline.metadata().encoded_feature_names,
        "input_ranges": preprocessing_pipeline.metadata().input_ranges,
        "product_types": preprocessing_pipeline.metadata().product_types,
        "decision_bands": {
            "severe_max": float(q_severe),
            "unusual_max": float(q_unusual),
        },
        "training_stats": {
            "anomaly_count": anomaly_count_train,
            "total_records": int(len(X_train)),
            "anomaly_rate": float(anomaly_count_train / len(X_train)),
        },
        "note": (
            "Isolation Forest output measures deviation from normal operating "
            "patterns. It is NOT a failure probability."
        ),
        "artifact_paths": {
            "anomaly_model": _relative_or_absolute(model_path),
            "preprocessing_transformer": str(
                (config.MODELS_DIR / "preprocessing_transformer.joblib").relative_to(
                    config.PROJECT_ROOT
                )
            ),
            "feature_metadata": str(
                (config.MODELS_DIR / "feature_metadata.json").relative_to(
                    config.PROJECT_ROOT
                )
            ),
        },
    }
    anomaly_metadata_path = model_dir / "anomaly_metadata.json"
    anomaly_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info(
        "Anomaly model trained: contamination=%s anomaly_count=%s total=%s",
        contamination,
        anomaly_count_train,
        len(X_train),
    )
    return {
        "metadata": metadata,
        "model_path": model_path,
        "model": model,
        "pipeline": preprocessing_pipeline,
    }


def load_anomaly_model() -> tuple[Any, PreprocessingPipeline, dict[str, Any]]:
    """Load the trained anomaly model, preprocessing pipeline, and metadata."""
    if not config.ANOMALY_MODEL_PATH.exists():
        raise AnomalyError(
            f"Anomaly model not found: {config.ANOMALY_MODEL_PATH}. Train the "
            "models first with: python scripts\\train_all_models.py"
        )
    anomaly_metadata_path = config.MODELS_DIR / "anomaly_metadata.json"
    if not anomaly_metadata_path.exists():
        raise AnomalyError(
            f"Anomaly metadata not found: {anomaly_metadata_path}. Train the "
            "models first."
        )
    model = joblib.load(config.ANOMALY_MODEL_PATH)
    pipeline = PreprocessingPipeline.load(config.MODELS_DIR)
    metadata = json.loads(anomaly_metadata_path.read_text(encoding="utf-8"))
    LOGGER.info("Loaded anomaly model from %s", config.ANOMALY_MODEL_PATH)
    return model, pipeline, metadata


def score_anomaly(
    model: Any,
    pipeline: PreprocessingPipeline,
    metadata: dict[str, Any],
    frame: pd.DataFrame,
) -> list[AnomalyResult]:
    """Score anomaly status for input rows.

    Returns one AnomalyResult per row. The anomaly_score is a normalized
    abnormality indicator (0 = most normal, higher = more anomalous), computed
    from the model's decision_function relative to trained bands.
    """
    decision_bands = metadata.get("decision_bands", {})
    q_severe = float(decision_bands.get("severe_max", ANOMALY_BAND_SEVERE_MAX))
    q_unusual = float(decision_bands.get("unusual_max", ANOMALY_BAND_UNUSUAL_MAX))

    required = list(config.INPUT_FEATURE_COLUMNS)
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise AnomalyError(
            "Input is missing required columns: " + ", ".join(missing)
        )

    X = pipeline.transform(
        frame[required].assign(**{config.TARGET_COLUMN: np.zeros(len(frame), dtype=int)})
    )
    decision_values = model.decision_function(X)

    # Normalize decision values to a 0..1 abnormality score for display.
    # Higher decision = more normal. When scoring a single row or identical values,
    # calibrate against the trained decision bands so normal inputs stay low.
    decision_min = float(np.min(decision_values))
    decision_max = float(np.max(decision_values))
    if decision_max > decision_min and len(decision_values) > 1:
        span = decision_max - decision_min
        normalized_scores = 1.0 - ((decision_values - decision_min) / span)
    else:
        band_low = q_severe - 0.15
        band_high = max(q_unusual + 0.15, q_severe + 0.25)
        band_span = band_high - band_low if band_high > band_low else 1.0
        normalized_scores = np.clip(1.0 - ((decision_values - band_low) / band_span), 0.0, 1.0)

    results: list[AnomalyResult] = []
    for decision_value, normalized_score in zip(decision_values, normalized_scores):
        if decision_value <= q_severe:
            label = ANOMALY_LABEL_SEVERE
            is_anomaly = True
        elif decision_value <= q_unusual:
            label = ANOMALY_LABEL_UNUSUAL
            is_anomaly = True
        else:
            label = ANOMALY_LABEL_NORMAL
            is_anomaly = False
        results.append(
            AnomalyResult(
                anomaly_score=float(normalized_score),
                anomaly_label=label,
                is_anomaly=is_anomaly,
                decision_function=float(decision_value),
                band_thresholds={
                    "severe_max": q_severe,
                    "unusual_max": q_unusual,
                },
            )
        )
    return results
