"""Preprocessing and target-preparation tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app import config
from src.preprocessing import (
    CATEGORY_NO_FAILURE,
    CATEGORY_UNSPECIFIED,
    FAILURE_CATEGORY_NAMES,
    FAILURE_CATEGORY_PRIORITY,
    FeatureMetadata,
    InvalidInputError,
    LeakageError,
    PreprocessingError,
    PreprocessingPipeline,
    add_failure_category_column,
    build_failure_category,
)

requires_real_dataset = pytest.mark.skipif(
    not config.DATASET_PATH.exists(),
    reason="AI4I dataset is not present; run the download helper to enable integration checks.",
)


def test_failure_category_no_failure() -> None:
    result = build_failure_category(0, {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0})
    assert result.category == CATEGORY_NO_FAILURE
    assert result.category_code is None
    assert result.target == 0


def test_failure_category_single_mode() -> None:
    result = build_failure_category(1, {"TWF": 0, "HDF": 1, "PWF": 0, "OSF": 0, "RNF": 0})
    assert result.category == FAILURE_CATEGORY_NAMES["HDF"]
    assert result.category_code == "HDF"
    assert result.target == 1


def test_failure_category_multi_mode_uses_deterministic_priority() -> None:
    # Several modes active; first in priority order wins.
    flags = {"TWF": 1, "HDF": 1, "PWF": 0, "OSF": 1, "RNF": 1}
    result = build_failure_category(1, flags)
    assert result.category == FAILURE_CATEGORY_NAMES["TWF"]
    assert result.category_code == "TWF"
    assert result.all_modes == ("TWF", "HDF", "OSF", "RNF")


def test_failure_category_failure_without_mode_is_unspecified() -> None:
    result = build_failure_category(1, {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0})
    assert result.category == CATEGORY_UNSPECIFIED
    assert result.category_code is None
    assert result.target == 1
    assert "no failure-mode flag" in result.reason.lower()


def test_failure_category_priority_order_is_documented() -> None:
    assert FAILURE_CATEGORY_PRIORITY == ("TWF", "HDF", "PWF", "OSF", "RNF")


def test_add_failure_category_column_keeps_target_intact() -> None:
    frame = pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "L1",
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
                "UDI": 2,
                "Product ID": "M1",
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 200,
                "Machine failure": 1,
                "TWF": 0,
                "HDF": 0,
                "PWF": 1,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )
    enriched = add_failure_category_column(frame)
    assert "failure_category" in enriched.columns
    assert "failure_category_code" in enriched.columns
    assert enriched.loc[0, "failure_category"] == CATEGORY_NO_FAILURE
    assert enriched.loc[1, "failure_category"] == FAILURE_CATEGORY_NAMES["PWF"]
    assert enriched["Machine failure"].tolist() == [0, 1]


def test_no_leakage_in_encoded_feature_names() -> None:
    frame = pd.DataFrame(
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
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 200,
                "Machine failure": 1,
                "TWF": 0,
                "HDF": 0,
                "PWF": 1,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )
    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)
    encoded = pipeline.metadata().encoded_feature_names
    protected = set(
        config.IDENTIFIER_COLUMNS
        + (config.TARGET_COLUMN,)
        + config.FAILURE_MODE_COLUMNS
    )
    leaked = [name for name in encoded if name in protected]
    assert not leaked, f"Leaked protected columns into encoded features: {leaked}"
    # Numerical raw names should be preserved.
    for col in config.NUMERICAL_FEATURE_COLUMNS:
        assert col in encoded


def test_preprocessing_transform_output_shape_and_values() -> None:
    frame = pd.DataFrame(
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
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 200,
                "Machine failure": 1,
                "TWF": 0,
                "HDF": 0,
                "PWF": 1,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )
    pipeline = PreprocessingPipeline()
    X = pipeline.fit_transform(frame)
    assert X.shape == (2, len(pipeline.metadata().encoded_feature_names))
    # Same preprocessing for inference: transform only.
    X2 = pipeline.transform(frame)
    assert np.array_equal(X, X2)


def test_preprocessing_saves_and_loads_metadata(tmp_path: Path) -> None:
    frame = pd.DataFrame(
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
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 200,
                "Machine failure": 1,
                "TWF": 0,
                "HDF": 0,
                "PWF": 1,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )
    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)
    pipeline.save(tmp_path)
    assert (tmp_path / "preprocessing_transformer.joblib").exists()
    assert (tmp_path / "feature_metadata.json").exists()

    loaded = PreprocessingPipeline.load(tmp_path)
    assert loaded.is_fitted
    assert loaded.metadata().input_feature_columns == tuple(
        config.INPUT_FEATURE_COLUMNS
    )
    assert loaded.metadata().target_column == config.TARGET_COLUMN
    assert loaded.metadata().random_seed == config.RANDOM_SEED
    assert loaded.metadata().product_types == config.PRODUCT_TYPES
    assert "Air temperature [K]" in loaded.metadata().input_ranges
    X_loaded = loaded.transform(frame)
    X_original = pipeline.transform(frame)
    assert np.array_equal(X_loaded, X_original)


def test_transform_rejects_missing_columns() -> None:
    pipeline = PreprocessingPipeline()
    pipeline.fit(
        pd.DataFrame(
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
    )
    bad = pd.DataFrame({"Type": ["L"]})
    with pytest.raises(InvalidInputError, match="missing required columns"):
        pipeline.transform(bad)


def test_transform_rejects_unfitted_pipeline() -> None:
    pipeline = PreprocessingPipeline()
    frame = pd.DataFrame(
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
    with pytest.raises(PreprocessingError, match="not fitted"):
        pipeline.transform(frame)


@requires_real_dataset
def test_real_dataset_preprocessing_fit_and_metadata() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    pipeline = PreprocessingPipeline()
    X = pipeline.fit_transform(frame)
    assert X.shape[0] == len(frame)
    metadata = pipeline.metadata()
    assert metadata.input_feature_columns == tuple(config.INPUT_FEATURE_COLUMNS)
    assert metadata.encoded_feature_names
    assert metadata.input_ranges["Air temperature [K]"]["min"] > 0
    assert metadata.input_ranges["Torque [Nm]"]["max"] > 0
    # Encoded features count: 5 numerical + 3 one-hot for Type = 8
    assert len(metadata.encoded_feature_names) == 8


@requires_real_dataset
def test_real_dataset_leakage_check() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)
    leaked = [
        name
        for name in pipeline.metadata().encoded_feature_names
        if name
        in set(config.IDENTIFIER_COLUMNS)
        | {config.TARGET_COLUMN}
        | set(config.FAILURE_MODE_COLUMNS)
    ]
    assert not leaked


@requires_real_dataset
def test_real_dataset_failure_category_distribution() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    enriched = add_failure_category_column(frame)
    counts = enriched["failure_category"].value_counts().to_dict()
    assert CATEGORY_NO_FAILURE in counts
    # No-failure category should match target 0 count.
    assert counts[CATEGORY_NO_FAILURE] == int((frame["Machine failure"] == 0).sum())
    failure_categories = {
        cat for cat in counts if cat not in (CATEGORY_NO_FAILURE, CATEGORY_UNSPECIFIED)
    }
    assert failure_categories <= set(FAILURE_CATEGORY_NAMES.values())


@requires_real_dataset
def test_input_range_report_flags_extreme_values() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    pipeline = PreprocessingPipeline()
    pipeline.fit(frame)
    report = pipeline.input_range_report(frame[list(config.INPUT_FEATURE_COLUMNS)])
    assert "Air temperature [K]" in report
    assert "Torque [Nm]" in report
    for column, stats in report.items():
        assert "min" in stats and "max" in stats and "median" in stats
        assert stats["out_of_range_low"] is False
        assert stats["out_of_range_high"] is False

    extreme = frame[list(config.INPUT_FEATURE_COLUMNS)].copy()
    extreme.loc[0, "Air temperature [K]"] = 999.0
    extreme_report = pipeline.input_range_report(extreme)
    assert extreme_report["Air temperature [K]"]["out_of_range_high"] is True
    assert extreme_report["Air temperature [K]"]["out_of_range_count"] >= 1


@requires_real_dataset
def test_training_and_inference_use_identical_preprocessing() -> None:
    from src.data_loader import load_dataset

    frame = load_dataset()
    train = frame.sample(frac=0.8, random_state=config.RANDOM_SEED)
    infer = frame.sample(frac=0.2, random_state=config.RANDOM_SEED + 1)

    pipeline_train = PreprocessingPipeline()
    X_train = pipeline_train.fit_transform(train)

    pipeline_infer = PreprocessingPipeline()
    X_infer = pipeline_infer.fit_transform(infer)

    # Same columns and same encoded feature order.
    assert pipeline_train.metadata().encoded_feature_names == pipeline_infer.metadata().encoded_feature_names
    assert X_train.shape[1] == X_infer.shape[1]
