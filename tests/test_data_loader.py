"""Dataset loading and validation tests.

Small in-memory frames are schema fixtures for error-path tests only. They are
never saved to the project data folder and are never used for model training.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from app import config
from src import data_loader
from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    load_dataset,
    load_dataset_with_summary,
    validate_dataset,
)

requires_real_dataset = pytest.mark.skipif(
    not config.DATASET_PATH.exists(),
    reason="AI4I dataset is not present; run the download helper to enable integration checks.",
)


def _valid_frame() -> pd.DataFrame:
    """Two-row schema fixture used only for validation tests."""
    return pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "L47181",
                "Type": "L",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
            {
                "UDI": 2,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 298.2,
                "Process temperature [K]": 308.7,
                "Rotational speed [rpm]": 1408,
                "Torque [Nm]": 46.3,
                "Tool wear [min]": 3,
                "Machine failure": 1,
                "TWF": 1,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False)
    return path


@requires_real_dataset
def test_real_dataset_loads_and_summarizes() -> None:
    frame, summary = load_dataset_with_summary()
    assert list(frame.columns) == list(config.EXPECTED_DATASET_COLUMNS)
    assert len(frame) == 10_000
    assert summary.rows == 10_000
    assert summary.columns == 14
    assert summary.failure_count_no == 9_661
    assert summary.failure_count_yes == 339
    assert summary.failure_rate == pytest.approx(0.0339)
    assert summary.missing_cells == 0
    assert summary.udi_unique is True
    assert summary.product_type_counts == {"L": 6000, "M": 2997, "H": 1003}
    assert summary.failure_mode_counts == {
        "TWF": 46,
        "HDF": 115,
        "PWF": 95,
        "OSF": 98,
        "RNF": 19,
    }
    assert summary.failure_without_mode_rows == 9
    assert summary.mode_without_failure_rows == 18
    assert summary.multilabel_failure_rows == 24


@requires_real_dataset
def test_load_dataset_returns_validated_frame() -> None:
    frame = load_dataset()
    assert frame["Machine failure"].isin([0, 1]).all()
    assert frame["Type"].isin(["L", "M", "H"]).all()
    assert not frame[list(config.INPUT_FEATURE_COLUMNS)].isna().any().any()


def test_missing_dataset_has_actionable_message(tmp_path: Path) -> None:
    missing = tmp_path / "ai4i2020.csv"
    with pytest.raises(DatasetNotFoundError, match="download_dataset"):
        load_dataset_with_summary(missing)


def test_empty_dataset_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "ai4i2020.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_dataset_with_summary(empty)


def test_missing_required_column_is_rejected(tmp_path: Path) -> None:
    frame = _valid_frame().drop(columns=["Torque [Nm]"])
    path = _write_csv(frame, tmp_path / "ai4i2020.csv")
    with pytest.raises(DatasetValidationError, match="Torque"):
        load_dataset_with_summary(path)


def test_duplicate_header_is_rejected(tmp_path: Path) -> None:
    header = list(config.EXPECTED_DATASET_COLUMNS)
    header.insert(header.index(config.TARGET_COLUMN) + 1, config.TARGET_COLUMN)
    path = tmp_path / "ai4i2020.csv"
    path.write_text(",".join(header) + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="duplicate column"):
        load_dataset_with_summary(path)


def test_non_binary_target_is_rejected(tmp_path: Path) -> None:
    frame = _valid_frame()
    frame.loc[0, config.TARGET_COLUMN] = 2
    path = _write_csv(frame, tmp_path / "ai4i2020.csv")
    with pytest.raises(DatasetValidationError, match="0 or 1"):
        load_dataset_with_summary(path)


def test_unsupported_product_type_is_rejected(tmp_path: Path) -> None:
    frame = _valid_frame()
    frame.loc[0, "Type"] = "X"
    path = _write_csv(frame, tmp_path / "ai4i2020.csv")
    with pytest.raises(DatasetValidationError, match="unsupported values"):
        load_dataset_with_summary(path)


def test_missing_feature_value_is_reported_not_imputed(tmp_path: Path) -> None:
    frame = _valid_frame()
    frame.loc[0, "Air temperature [K]"] = None
    path = _write_csv(frame, tmp_path / "ai4i2020.csv")
    loaded, summary = load_dataset_with_summary(path)
    assert summary.missing_cells == 1
    assert summary.missing_by_column == {"Air temperature [K]": 1}
    assert pd.isna(loaded.loc[0, "Air temperature [K]"])


def test_exact_duplicate_rows_are_removed_and_reported(tmp_path: Path) -> None:
    frame = _valid_frame()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    path = _write_csv(duplicated, tmp_path / "ai4i2020.csv")
    loaded, summary = load_dataset_with_summary(path)
    assert len(loaded) == 2
    assert summary.duplicate_rows_removed == 1


def test_unexpected_columns_are_reported_without_breaking_load(tmp_path: Path) -> None:
    frame = _valid_frame()
    frame["Operator note"] = "test"
    path = _write_csv(frame, tmp_path / "ai4i2020.csv")
    loaded, summary = load_dataset_with_summary(path)
    assert summary.unexpected_columns == ("Operator note",)
    assert "Operator note" in loaded.columns


def test_file_size_safety_limit_is_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_csv(_valid_frame(), tmp_path / "ai4i2020.csv")
    monkeypatch.setattr(data_loader, "MAX_DATASET_BYTES", 10)
    with pytest.raises(DatasetValidationError, match="safety limit"):
        load_dataset_with_summary(path)


def test_validate_dataset_accepts_valid_fixture() -> None:
    validate_dataset(_valid_frame())
