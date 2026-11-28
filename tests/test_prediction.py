"""Supervised failure-model prediction tests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app import config
from src.preprocessing import PreprocessingPipeline

requires_models = pytest.mark.skipif(
    not config.FAILURE_MODEL_PATH.exists(),
    reason="Trained model not present; run python scripts\\train_all_models.py to enable prediction checks.",
)


def _make_sample_input() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Type": "L",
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
                "Air temperature [K]": 301.0,
                "Process temperature [K]": 311.0,
                "Rotational speed [rpm]": 1550,
                "Torque [Nm]": 65.0,
                "Tool wear [min]": 220,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )


@requires_models
def test_model_and_preprocessing_artifacts_exist() -> None:
    assert config.FAILURE_MODEL_PATH.exists()
    assert config.MODEL_METADATA_PATH.exists()
    assert config.MODEL_METRICS_PATH.exists()
    assert config.CONFUSION_MATRIX_PATH.exists()
    assert config.FEATURE_METADATA_PATH.exists()


@requires_models
def test_metrics_json_has_required_fields() -> None:
    metrics = json.loads(config.MODEL_METRICS_PATH.read_text(encoding="utf-8"))
    required = {
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    }
    assert required.issubset(set(metrics.keys()))
    confusion = metrics["confusion_matrix"]
    assert "true_negative" in confusion
    assert "false_positive" in confusion
    assert "false_negative" in confusion
    assert "true_positive" in confusion


@requires_models
def test_prediction_output_shape_and_validity() -> None:
    pipeline = PreprocessingPipeline.load(config.MODELS_DIR)
    model = joblib.load(config.FAILURE_MODEL_PATH)
    frame = _make_sample_input()

    X = pipeline.transform(frame)
    assert X.shape == (2, len(pipeline.metadata().encoded_feature_names))

    predictions = model.predict(X)
    scores = model.predict_proba(X)[:, 1]

    assert predictions.shape == (2,)
    assert scores.shape == (2,)
    assert set(np.unique(predictions).tolist()) <= {0, 1}
    assert (scores >= 0.0).all() and (scores <= 1.0).all()


@requires_models
def test_target_columns_do_not_leak_into_model_inputs() -> None:
    pipeline = PreprocessingPipeline.load(config.MODELS_DIR)
    protected = set(
        config.IDENTIFIER_COLUMNS
        + (config.TARGET_COLUMN,)
        + config.FAILURE_MODE_COLUMNS
    )
    leaked = [
        name
        for name in pipeline.metadata().encoded_feature_names
        if name in protected
    ]
    assert not leaked


@requires_models
def test_metadata_matches_training_configuration() -> None:
    metadata = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["model_type"] == "RandomForestClassifier"
    assert metadata["random_seed"] == config.RANDOM_SEED
    assert metadata["test_size"] == 0.2
    assert metadata["target_column"] == config.TARGET_COLUMN
    assert set(metadata["feature_columns"]) == set(config.INPUT_FEATURE_COLUMNS)
    assert metadata["encoded_feature_names"]
    assert metadata["input_ranges"]
    assert metadata["product_types"] == list(config.PRODUCT_TYPES)
    assert metadata["artifact_paths"]["failure_model"]
    assert metadata["metrics"]["precision"] is not None
    assert metadata["metrics"]["recall"] is not None
    assert metadata["metrics"]["f1_score"] is not None


@requires_models
def test_confusion_matrix_png_exists() -> None:
    data = config.CONFUSION_MATRIX_PATH.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


@requires_models
def test_high_torque_high_wear_receives_higher_risk() -> None:
    """Sanity check: extreme wear/torque inputs produce elevated risk."""
    pipeline = PreprocessingPipeline.load(config.MODELS_DIR)
    model = joblib.load(config.FAILURE_MODEL_PATH)

    normal = pd.DataFrame(
        [
            {
                "Type": "L",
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
    extreme = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 304.0,
                "Process temperature [K]": 313.0,
                "Rotational speed [rpm]": 2800,
                "Torque [Nm]": 76.0,
                "Tool wear [min]": 250,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        ]
    )

    normal_score = float(model.predict_proba(pipeline.transform(normal))[0, 1])
    extreme_score = float(model.predict_proba(pipeline.transform(extreme))[0, 1])
    assert extreme_score > normal_score
