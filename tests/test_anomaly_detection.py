"""Anomaly detection tests for Isolation Forest."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app import config
from src.anomaly_detection import (
    ANOMALY_LABEL_NORMAL,
    ANOMALY_LABEL_SEVERE,
    ANOMALY_LABEL_UNUSUAL,
    DEFAULT_CONTAMINATION,
    MissingPreprocessingError,
    score_anomaly,
    train_anomaly_model,
)
from src.preprocessing import PreprocessingPipeline

requires_models = pytest.mark.skipif(
    not config.ANOMALY_MODEL_PATH.exists(),
    reason="Trained anomaly model not present; run python scripts\\train_all_models.py.",
)


def test_default_contamination_is_valid() -> None:
    assert 0.0 < DEFAULT_CONTAMINATION < 0.5


def test_train_anomaly_model_creates_artifacts(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "Type": "L",
                "UDI": 1,
                "Product ID": "L0001",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
            {
                "Type": "M",
                "UDI": 2,
                "Product ID": "M0002",
                "Air temperature [K]": 301.0,
                "Process temperature [K]": 311.0,
                "Rotational speed [rpm]": 1550,
                "Torque [Nm]": 65.0,
                "Tool wear [min]": 220,
                "Machine failure": 1,
                "TWF": 1,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
            {
                "Type": "H",
                "UDI": 3,
                "Product ID": "H0003",
                "Air temperature [K]": 299.0,
                "Process temperature [K]": 309.0,
                "Rotational speed [rpm]": 1450,
                "Torque [Nm]": 35.0,
                "Tool wear [min]": 50,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )
    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)
    csv_path = tmp_path / "ai4i2020.csv"
    frame.to_csv(csv_path, index=False)
    model_dir = tmp_path / "models"
    result = train_anomaly_model(
        dataset_path=csv_path,
        preprocessing_pipeline=pipeline,
        contamination=0.33,
        model_dir=model_dir,
    )
    assert result["metadata"]["model_type"] == "IsolationForest"
    assert result["metadata"]["contamination"] == 0.33
    assert result["metadata"]["train_records"] == 3
    assert result["model"] is not None
    assert result["pipeline"] is not None
    assert result["metadata"]["artifact_paths"]["anomaly_model"]
    assert (model_dir / "anomaly_model.joblib").exists()
    assert (model_dir / "anomaly_metadata.json").exists()


def test_train_anomaly_model_rejects_invalid_contamination() -> None:
    pipeline = PreprocessingPipeline()
    frame = pd.DataFrame(
        [
            {
                "Type": "L",
                "UDI": 1,
                "Product ID": "L0001",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        ]
    )
    pipeline.fit(frame)
    with pytest.raises(Exception, match="Contamination must be between"):
        train_anomaly_model(
            dataset_path=None,
            preprocessing_pipeline=pipeline,
            contamination=0.9,
        )


def test_train_anomaly_model_requires_fitted_pipeline() -> None:
    pipeline = PreprocessingPipeline()
    with pytest.raises(MissingPreprocessingError):
        train_anomaly_model(
            dataset_path=None,
            preprocessing_pipeline=pipeline,
        )


@requires_models
def test_anomaly_model_artifact_exists() -> None:
    assert config.ANOMALY_MODEL_PATH.exists()
    anomaly_metadata_path = config.MODELS_DIR / "anomaly_metadata.json"
    assert anomaly_metadata_path.exists()


@requires_models
def test_anomaly_metadata_is_complete() -> None:
    anomaly_metadata_path = config.MODELS_DIR / "anomaly_metadata.json"
    metadata = json.loads(anomaly_metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_type"] == "IsolationForest"
    assert metadata["random_seed"] == config.RANDOM_SEED
    assert metadata["contamination"] == DEFAULT_CONTAMINATION
    assert set(metadata["feature_columns"]) == set(config.INPUT_FEATURE_COLUMNS)
    assert metadata["encoded_feature_names"]
    assert metadata["decision_bands"]["severe_max"] is not None
    assert metadata["decision_bands"]["unusual_max"] is not None
    assert metadata["training_stats"]["total_records"] > 0
    assert "NOT a failure probability" in metadata["note"]


@requires_models
def test_score_anomaly_output_shape_and_labels() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    model, pipeline, metadata = __import__(
        "src.anomaly_detection", fromlist=["load_anomaly_model"]
    ).load_anomaly_model()

    sample = frame[list(config.INPUT_FEATURE_COLUMNS)].head(10)
    results = score_anomaly(model, pipeline, metadata, sample)

    assert len(results) == 10
    for result in results:
        assert 0.0 <= result.anomaly_score <= 1.0
        assert result.anomaly_label in (
            ANOMALY_LABEL_NORMAL,
            ANOMALY_LABEL_UNUSUAL,
            ANOMALY_LABEL_SEVERE,
        )
        assert isinstance(result.is_anomaly, bool)
        assert "severe_max" in result.band_thresholds
        assert "unusual_max" in result.band_thresholds


@requires_models
def test_anomaly_output_is_not_failure_probability() -> None:
    """Anomaly score must not be confused with failure probability."""
    from src.data_loader import load_dataset

    frame = load_dataset()
    model, pipeline, metadata = __import__(
        "src.anomaly_detection", fromlist=["load_anomaly_model"]
    ).load_anomaly_model()

    sample = frame[list(config.INPUT_FEATURE_COLUMNS)].head(5)
    results = score_anomaly(model, pipeline, metadata, sample)

    # Labels are human-readable condition statements, not probabilities.
    for result in results:
        assert result.anomaly_label.startswith(("No significant", "Unusual", "Severe"))
    # The anomaly_score is a 0..1 abnormality indicator, not a failure probability.
    assert all(0.0 <= r.anomaly_score <= 1.0 for r in results)


@requires_models
def test_extreme_input_receives_higher_anomaly_score() -> None:
    """Sanity check: extreme inputs score more anomalous than normal inputs."""
    from src.data_loader import load_dataset

    frame = load_dataset()
    model, pipeline, metadata = __import__(
        "src.anomaly_detection", fromlist=["load_anomaly_model"]
    ).load_anomaly_model()

    normal = pd.DataFrame(
        [
            {
                "Type": "L",
                "UDI": 1,
                "Product ID": "L0001",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
            }
        ]
    )
    extreme = pd.DataFrame(
        [
            {
                "Type": "H",
                "Air temperature [K]": 304.0,
                "Process temperature [K]": 313.0,
                "Rotational speed [rpm]": 2800,
                "Torque [Nm]": 76.0,
                "Tool wear [min]": 250,
            }
        ]
    )

    normal_result = score_anomaly(model, pipeline, metadata, normal)[0]
    extreme_result = score_anomaly(model, pipeline, metadata, extreme)[0]
    assert extreme_result.anomaly_score >= normal_result.anomaly_score


def test_anomaly_labels_use_words_not_probability() -> None:
    assert ANOMALY_LABEL_NORMAL == "No significant anomaly detected"
    assert ANOMALY_LABEL_UNUSUAL == "Unusual operating condition detected"
    assert ANOMALY_LABEL_SEVERE == "Severe abnormality detected"
