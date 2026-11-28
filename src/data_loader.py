"""Safe loading, validation, and summarization for the AI4I 2020 dataset.

This module never generates training data. It reads a local CSV, validates the
expected schema and target domains, removes only fully identical duplicate rows,
and returns a summary for the application.

The primary supervised target is the ``Machine failure`` column. The five
failure-mode columns (TWF, HDF, PWF, OSF, RNF) are informational labels. The
official dataset contains a small number of records whose binary failure label
and failure-mode flags do not align; those are reported rather than hidden.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app import config

LOGGER = logging.getLogger(config.APP_LOGGER_NAME)
MAX_DATASET_BYTES = 50 * 1024 * 1024


class DatasetError(Exception):
    """Base class for actionable, user-safe dataset errors."""


class DatasetNotFoundError(DatasetError):
    """The configured dataset file is absent or cannot be read."""


class DatasetValidationError(DatasetError):
    """The dataset does not meet the expected schema or target rules."""


@dataclass(frozen=True)
class DatasetSummary:
    source_path: str
    file_size_bytes: int
    rows: int
    columns: int
    duplicate_rows_removed: int
    duplicate_input_rows: int
    unexpected_columns: tuple[str, ...]
    missing_cells: int
    missing_by_column: dict[str, int]
    product_type_counts: dict[str, int]
    failure_count_no: int
    failure_count_yes: int
    failure_rate: float
    failure_mode_counts: dict[str, int]
    multilabel_failure_rows: int
    failure_without_mode_rows: int
    mode_without_failure_rows: int
    numerical_ranges: dict[str, dict[str, float]]
    udi_unique: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a UI-friendly dictionary; model training does not use this."""
        return asdict(self)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(path)


def _resolve_dataset_path(dataset_path: str | Path | None) -> Path:
    if dataset_path is None:
        return config.DATASET_PATH.resolve()
    path = Path(dataset_path).expanduser()
    if not path.is_absolute():
        path = config.PROJECT_ROOT / path
    return path.resolve()


def _inspect_dataset_file(path: Path) -> int:
    display = _display_path(path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset file not found at {display}. Download ai4i2020.csv from the "
            "UCI repository or run: python scripts\\download_dataset.py"
        )
    if not path.is_file():
        raise DatasetNotFoundError(f"Dataset path is not a file: {display}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        LOGGER.warning("Dataset file could not be inspected: %s", exc)
        raise DatasetNotFoundError(
            f"The dataset file could not be read: {display}. Check file permissions."
        ) from exc
    if size == 0:
        raise DatasetValidationError(
            f"The dataset file is empty: {display}. Replace it with the complete "
            "AI4I 2020 CSV, then reload the application."
        )
    if size > MAX_DATASET_BYTES:
        raise DatasetValidationError(
            "The dataset file is larger than the expected safety limit of 50 MB. "
            "Confirm that you selected the AI4I 2020 CSV and not another file."
        )
    return size


def _read_header(path: Path) -> tuple[str, ...]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), None)
    except UnicodeDecodeError as exc:
        LOGGER.warning("Dataset encoding error: %s", exc)
        raise DatasetValidationError(
            "The dataset could not be decoded as UTF-8. Save the CSV as UTF-8 and retry."
        ) from exc
    except OSError as exc:
        LOGGER.warning("Dataset header read error: %s", exc)
        raise DatasetNotFoundError(
            "The dataset file could not be opened. Check file permissions and retry."
        ) from exc
    except csv.Error as exc:
        LOGGER.warning("Dataset header format error: %s", exc)
        raise DatasetValidationError(
            "The dataset header could not be parsed. Use the original comma-separated CSV."
        ) from exc

    if not header:
        raise DatasetValidationError("The dataset has no header row.")
    if len(header) < 2:
        raise DatasetValidationError(
            "The dataset does not look like a comma-separated CSV. Use the original "
            "AI4I 2020 CSV with comma-separated columns."
        )
    if any(not column.strip() for column in header):
        raise DatasetValidationError("The dataset header contains an empty column name.")
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise DatasetValidationError(
            "The dataset header contains duplicate column names: "
            + ", ".join(duplicates)
            + ". Keep each expected column exactly once."
        )
    return tuple(header)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(
            path,
            sep=",",
            encoding="utf-8-sig",
            header=0,
            low_memory=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(
            "The dataset contains no data rows. Use the complete AI4I 2020 CSV."
        ) from exc
    except UnicodeDecodeError as exc:
        LOGGER.warning("Dataset encoding error: %s", exc)
        raise DatasetValidationError(
            "The dataset could not be decoded as UTF-8. Save the CSV as UTF-8 and retry."
        ) from exc
    except (pd.errors.ParserError, ValueError) as exc:
        LOGGER.warning("Dataset parse error: %s", exc)
        raise DatasetValidationError(
            "The dataset could not be parsed as CSV. Confirm that the file is the "
            "original comma-separated AI4I 2020 dataset and uses a header row."
        ) from exc
    except OSError as exc:
        LOGGER.warning("Dataset read error: %s", exc)
        raise DatasetNotFoundError(
            "The dataset file could not be read. Check file permissions and retry."
        ) from exc

    if frame.empty:
        raise DatasetValidationError(
            "The dataset contains no data rows. Use the complete AI4I 2020 CSV."
        )
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    """Validate required columns, data types, target domains, and product types.

    Missing feature values are permitted and reported; imputation belongs in the
    preprocessing pipeline. Binary target or failure-mode values outside 0/1 are
    rejected because they would make supervised training ambiguous.
    """
    if frame.empty:
        raise DatasetValidationError("The dataset has no rows to validate.")

    if frame.columns.duplicated().any():
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()].tolist()))
        raise DatasetValidationError(
            "Duplicate columns were detected: " + ", ".join(map(str, duplicates)) + "."
        )

    expected = list(config.EXPECTED_DATASET_COLUMNS)
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            "The dataset is missing required columns: "
            + ", ".join(missing)
            + ". Keep the original AI4I 2020 column names and a comma-separated header."
        )

    unexpected = [str(column) for column in frame.columns if column not in expected]
    if unexpected:
        LOGGER.warning("Dataset contains unexpected columns: %s", ", ".join(unexpected))

    for column in config.NUMERICAL_FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise DatasetValidationError(
                f"Column '{column}' must be numeric. Check for text values, stray "
                "units, or a shifted CSV delimiter."
            )
        if frame[column].isna().all():
            raise DatasetValidationError(
                f"Column '{column}' is entirely empty and cannot be used for analysis."
            )

    binary_columns = (config.TARGET_COLUMN,) + tuple(config.FAILURE_MODE_COLUMNS)
    for column in binary_columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise DatasetValidationError(
                f"Column '{column}' must be numeric and contain only 0 or 1 values."
            )
        non_null = frame[column].dropna()
        invalid = sorted({value for value in non_null.unique() if value not in (0, 1)})
        if invalid:
            raise DatasetValidationError(
                f"Column '{column}' must contain only 0 or 1 values. "
                f"Found: {', '.join(map(str, invalid[:5]))}."
            )

    target_values = set(frame[config.TARGET_COLUMN].dropna().astype(int).unique())
    if target_values != {0, 1}:
        raise DatasetValidationError(
            "The 'Machine failure' target must contain both 0 (no failure) and 1 "
            "(failure) values. The dataset cannot train a classifier otherwise."
        )

    type_values = set(frame["Type"].dropna().astype(str).unique())
    if not type_values:
        raise DatasetValidationError(
            "Column 'Type' is entirely empty. Expected product types L, M, or H."
        )
    unsupported = sorted(type_values - set(config.PRODUCT_TYPES))
    if unsupported:
        raise DatasetValidationError(
            "Column 'Type' contains unsupported values: "
            + ", ".join(unsupported[:10])
            + ". Expected L, M, or H."
        )


def summarize_dataset(
    frame: pd.DataFrame,
    *,
    source_path: str = "",
    file_size_bytes: int = 0,
    duplicate_rows_removed: int = 0,
) -> DatasetSummary:
    """Build a deterministic summary of a validated dataset.

    Duplicate input snapshots are reported but intentionally kept because equal
    sensor readings can represent separate machine observations. Only fully
    identical rows are removed by the loader.
    """
    missing_series = frame[list(config.EXPECTED_DATASET_COLUMNS)].isna().sum()
    missing_by_column = {
        str(column): int(count)
        for column, count in missing_series.items()
        if int(count) > 0
    }

    type_counts = frame["Type"].dropna().astype(str).value_counts()
    failure_counts = frame[config.TARGET_COLUMN].dropna().astype(int).value_counts()
    failure_no = int(failure_counts.get(0, 0))
    failure_yes = int(failure_counts.get(1, 0))
    labelled = failure_no + failure_yes
    failure_rate = (failure_yes / labelled) if labelled else 0.0

    mode_counts = {
        mode: int(frame[mode].fillna(0).astype(int).sum())
        for mode in config.FAILURE_MODE_COLUMNS
    }
    mode_total = frame[list(config.FAILURE_MODE_COLUMNS)].fillna(0).sum(axis=1)
    target = frame[config.TARGET_COLUMN]

    ranges: dict[str, dict[str, float]] = {}
    for column in config.NUMERICAL_FEATURE_COLUMNS:
        values = frame[column].dropna()
        ranges[column] = {
            "min": float(values.min()),
            "median": float(values.median()),
            "max": float(values.max()),
        }

    unexpected = tuple(
        str(column)
        for column in frame.columns
        if column not in config.EXPECTED_DATASET_COLUMNS
    )

    return DatasetSummary(
        source_path=source_path,
        file_size_bytes=int(file_size_bytes),
        rows=int(len(frame)),
        columns=int(len(frame.columns)),
        duplicate_rows_removed=int(duplicate_rows_removed),
        duplicate_input_rows=int(
            frame.duplicated(subset=list(config.INPUT_FEATURE_COLUMNS)).sum()
        ),
        unexpected_columns=unexpected,
        missing_cells=int(missing_series.sum()),
        missing_by_column=missing_by_column,
        product_type_counts={
            product_type: int(type_counts.get(product_type, 0))
            for product_type in config.PRODUCT_TYPES
        },
        failure_count_no=failure_no,
        failure_count_yes=failure_yes,
        failure_rate=float(failure_rate),
        failure_mode_counts=mode_counts,
        multilabel_failure_rows=int((mode_total > 1).sum()),
        failure_without_mode_rows=int(((target == 1) & (mode_total == 0)).sum()),
        mode_without_failure_rows=int(((target == 0) & (mode_total > 0)).sum()),
        numerical_ranges=ranges,
        udi_unique=bool(frame["UDI"].is_unique),
    )


def load_dataset_with_summary(
    dataset_path: str | Path | None = None,
) -> tuple[pd.DataFrame, DatasetSummary]:
    """Load, validate, de-duplicate, and summarize the AI4I dataset.

    Raises ``DatasetNotFoundError`` or ``DatasetValidationError`` with a message
    suitable for the interface. Raw rows are never fabricated or substituted.
    """
    path = _resolve_dataset_path(dataset_path)
    file_size = _inspect_dataset_file(path)
    _read_header(path)
    frame = _read_csv(path)
    validate_dataset(frame)

    duplicate_rows_removed = int(frame.duplicated().sum())
    if duplicate_rows_removed:
        frame = frame.drop_duplicates(keep="first").reset_index(drop=True)
        LOGGER.info("Removed %s fully identical duplicate row(s)", duplicate_rows_removed)

    target_missing = int(frame[config.TARGET_COLUMN].isna().sum())
    if target_missing:
        LOGGER.warning(
            "Dataset contains %s row(s) without a Machine failure label; "
            "supervised preprocessing must drop them explicitly.",
            target_missing,
        )

    summary = summarize_dataset(
        frame,
        source_path=_display_path(path),
        file_size_bytes=file_size,
        duplicate_rows_removed=duplicate_rows_removed,
    )
    LOGGER.info(
        "Dataset validated: rows=%s columns=%s failures=%s missing_cells=%s",
        summary.rows,
        summary.columns,
        summary.failure_count_yes,
        summary.missing_cells,
    )
    return frame, summary


def load_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Return a validated dataset DataFrame, raising a clear dataset error."""
    frame, _summary = load_dataset_with_summary(dataset_path)
    return frame
