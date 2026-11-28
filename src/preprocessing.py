"""Reusable preprocessing and target-preparation logic.

Responsibilities:
- Separate identifiers, categorical inputs, numerical inputs, targets, and
  failure-mode category columns.
- Build a deterministic failure-category rule for records with multiple or
  missing failure labels. The rule is documented; it is not claimed to be
  objectively correct.
- Fit a ColumnTransformer once on training data and reuse the same fitted
  transformer for inference, so training and inference use identical logic.
- Prevent target leakage: target and failure-mode columns are never inputs.
- Save fitted preprocessing artifacts and feature metadata for reuse.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from app import config

LOGGER = logging.getLogger(config.APP_LOGGER_NAME)

# Deterministic failure-category priority when several failure-mode flags are
# active for one record. This is an application convention, not an industrial
# standard.
FAILURE_CATEGORY_PRIORITY: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")
FAILURE_CATEGORY_NAMES: dict[str, str] = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
    "RNF": "Random failure",
}
CATEGORY_NO_FAILURE = "No failure"
CATEGORY_UNSPECIFIED = "Unspecified failure"


class PreprocessingError(Exception):
    """Base class for actionable preprocessing errors."""


class LeakageError(PreprocessingError):
    """A target or failure-mode column was found where only inputs are allowed."""


class InvalidInputError(PreprocessingError):
    """User-supplied input failed validation."""


@dataclass(frozen=True)
class FeatureMetadata:
    input_feature_columns: tuple[str, ...]
    categorical_feature_columns: tuple[str, ...]
    numerical_feature_columns: tuple[str, ...]
    identifier_columns: tuple[str, ...]
    target_column: str
    failure_mode_columns: tuple[str, ...]
    encoded_feature_names: tuple[str, ...]
    product_types: tuple[str, ...]
    product_type_labels: dict[str, str]
    input_ranges: dict[str, dict[str, float]]
    random_seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FailureCategoryResult:
    category: str
    category_code: str | None
    reason: str
    all_modes: tuple[str, ...]
    target: int


def build_failure_category(
    target_value: int | float | None,
    mode_flags: dict[str, int | float | None] | pd.Series,
) -> FailureCategoryResult:
    """Deterministically map a failure record to one failure category.

    Rule:
    - If Machine failure == 0 -> "No failure".
    - If Machine failure == 1 and at least one failure-mode flag is active ->
      choose the first active flag in FAILURE_CATEGORY_PRIORITY order.
    - If Machine failure == 1 and no failure-mode flag is active ->
      "Unspecified failure".

    This rule is stable and documented. Because the official dataset contains
    records where the binary target and failure-mode flags disagree, this
    mapping cannot be presented as objectively correct.
    """
    target = int(target_value) if target_value is not None else 0

    active_modes: list[str] = []
    if mode_flags is not None:
        for mode in FAILURE_CATEGORY_PRIORITY:
            try:
                value = mode_flags[mode]
            except (KeyError, TypeError):
                continue
            if pd.isna(value):
                continue
            if int(value) == 1:
                active_modes.append(mode)

    if target == 0:
        return FailureCategoryResult(
            category=CATEGORY_NO_FAILURE,
            category_code=None,
            reason="Primary target is 0: no machine failure recorded.",
            all_modes=tuple(active_modes),
            target=0,
        )

    if active_modes:
        chosen = active_modes[0]
        return FailureCategoryResult(
            category=FAILURE_CATEGORY_NAMES[chosen],
            category_code=chosen,
            reason=(
                f"Primary target is 1 and failure modes are active. "
                f"Using deterministic priority: "
                f"{', '.join(FAILURE_CATEGORY_PRIORITY)}. "
                f"Selected first active mode: {chosen}."
            ),
            all_modes=tuple(active_modes),
            target=1,
        )

    return FailureCategoryResult(
        category=CATEGORY_UNSPECIFIED,
        category_code=None,
        reason=(
            "Primary target is 1 but no failure-mode flag is active. "
            "Displayed as 'Unspecified failure' because the official data does "
            "not record a mode for this record."
        ),
        all_modes=tuple(),
        target=1,
    )


def add_failure_category_column(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a deterministic failure_category column to a dataset frame.

    The primary ``Machine failure`` column remains the supervised target. The
    new ``failure_category`` column is informational only.
    """
    result_frame = frame.copy()
    categories: list[str] = []
    codes: list[str | None] = []
    for _, row in result_frame.iterrows():
        cat = build_failure_category(
            row[config.TARGET_COLUMN],
            row[list(config.FAILURE_MODE_COLUMNS)],
        )
        categories.append(cat.category)
        codes.append(cat.category_code)
    result_frame["failure_category"] = categories
    result_frame["failure_category_code"] = codes
    return result_frame


def _assert_no_leakage(input_columns: list[str]) -> None:
    protected = list(config.IDENTIFIER_COLUMNS) + [
        config.TARGET_COLUMN,
    ] + list(config.FAILURE_MODE_COLUMNS)
    leaked = [col for col in input_columns if col in protected]
    if leaked:
        raise LeakageError(
            "Target leakage detected: protected columns were included as inputs: "
            + ", ".join(leaked)
            + ". Remove them before fitting or transforming."
        )


class PreprocessingPipeline:
    """Fit-once, transform-many preprocessing for model inputs.

    The fitted ColumnTransformer and FeatureMetadata are saved together so that
    training and inference always use identical preprocessing.
    """

    def __init__(self) -> None:
        self._transformer: ColumnTransformer | None = None
        self._metadata: FeatureMetadata | None = None

    @property
    def is_fitted(self) -> bool:
        return self._transformer is not None and self._metadata is not None

    def fit(self, train_frame: pd.DataFrame) -> "PreprocessingPipeline":
        """Fit preprocessing on training data only.

        Raises ``LeakageError`` if target/failure-mode/identifier columns leak
        into inputs. Raises ``PreprocessingError`` if required columns are
        missing or empty.
        """
        required = list(config.INPUT_FEATURE_COLUMNS)
        missing = [col for col in required if col not in train_frame.columns]
        if missing:
            raise PreprocessingError(
                "Training data is missing required input columns: "
                + ", ".join(missing)
            )
        _assert_no_leakage(required)

        numerical = list(config.NUMERICAL_FEATURE_COLUMNS)
        categorical = list(config.CATEGORICAL_FEATURE_COLUMNS)

        self._transformer = ColumnTransformer(
            transformers=[
                ("num", "passthrough", numerical),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    categorical,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self._transformer.fit(train_frame[required])

        encoded_names = tuple(str(name) for name in self._transformer.get_feature_names_out())

        input_ranges: dict[str, dict[str, float]] = {}
        for column in numerical:
            values = train_frame[column].dropna()
            if values.empty:
                raise PreprocessingError(
                    f"Training column '{column}' has no numeric values."
                )
            input_ranges[column] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "median": float(values.median()),
            }

        self._metadata = FeatureMetadata(
            input_feature_columns=tuple(required),
            categorical_feature_columns=tuple(categorical),
            numerical_feature_columns=tuple(numerical),
            identifier_columns=config.IDENTIFIER_COLUMNS,
            target_column=config.TARGET_COLUMN,
            failure_mode_columns=config.FAILURE_MODE_COLUMNS,
            encoded_feature_names=encoded_names,
            product_types=config.PRODUCT_TYPES,
            product_type_labels=config.PRODUCT_TYPE_LABELS,
            input_ranges=input_ranges,
            random_seed=config.RANDOM_SEED,
        )
        LOGGER.info(
            "Preprocessing fitted on %s training rows with %s encoded features.",
            len(train_frame),
            len(encoded_names),
        )
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform inputs using the fitted preprocessor.

        Validates required columns and rejects missing required inputs clearly.
        Values outside training ranges are reported through ``input_range_report``
        but do not block transformation.
        """
        if not self.is_fitted:
            raise PreprocessingError(
                "Preprocessing pipeline is not fitted. Fit it on training data "
                "or load saved artifacts before transforming."
            )
        required = list(config.INPUT_FEATURE_COLUMNS)
        missing = [col for col in required if col not in frame.columns]
        if missing:
            raise InvalidInputError(
                "Input is missing required columns: " + ", ".join(missing)
            )
        _assert_no_leakage(required)
        return self._transformer.transform(frame[required])

    def fit_transform(self, train_frame: pd.DataFrame) -> np.ndarray:
        self.fit(train_frame)
        return self.transform(train_frame)

    def save(self, model_dir: str | Path = config.MODELS_DIR) -> None:
        """Persist the fitted transformer and feature metadata."""
        if not self.is_fitted:
            raise PreprocessingError("Cannot save an unfitted preprocessing pipeline.")
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        transformer_path = model_dir / "preprocessing_transformer.joblib"
        metadata_path = model_dir / "feature_metadata.json"
        joblib.dump(self._transformer, transformer_path)
        metadata_path.write_text(
            json.dumps(self._metadata.to_dict(), indent=2), encoding="utf-8"
        )
        LOGGER.info(
            "Saved preprocessing transformer to %s and metadata to %s",
            transformer_path,
            metadata_path,
        )

    @classmethod
    def load(cls, model_dir: str | Path = config.MODELS_DIR) -> "PreprocessingPipeline":
        """Load a previously fitted preprocessing pipeline."""
        model_dir = Path(model_dir)
        transformer_path = model_dir / "preprocessing_transformer.joblib"
        metadata_path = model_dir / "feature_metadata.json"
        if not transformer_path.exists():
            raise PreprocessingError(
                f"Preprocessing transformer not found: {transformer_path}. Train "
                "the models first."
            )
        if not metadata_path.exists():
            raise PreprocessingError(
                f"Feature metadata not found: {metadata_path}. Train the models "
                "first."
            )
        instance = cls()
        instance._transformer = joblib.load(transformer_path)
        metadata_dict = json.loads(metadata_path.read_text(encoding="utf-8"))
        instance._metadata = FeatureMetadata(
            input_feature_columns=tuple(metadata_dict["input_feature_columns"]),
            categorical_feature_columns=tuple(
                metadata_dict["categorical_feature_columns"]
            ),
            numerical_feature_columns=tuple(
                metadata_dict["numerical_feature_columns"]
            ),
            identifier_columns=tuple(metadata_dict["identifier_columns"]),
            target_column=metadata_dict["target_column"],
            failure_mode_columns=tuple(metadata_dict["failure_mode_columns"]),
            encoded_feature_names=tuple(metadata_dict["encoded_feature_names"]),
            product_types=tuple(metadata_dict["product_types"]),
            product_type_labels=metadata_dict["product_type_labels"],
            input_ranges=metadata_dict["input_ranges"],
            random_seed=int(metadata_dict["random_seed"]),
        )
        LOGGER.info("Loaded preprocessing pipeline from %s", model_dir)
        return instance

    def metadata(self) -> FeatureMetadata:
        if not self.is_fitted:
            raise PreprocessingError("Preprocessing pipeline is not fitted.")
        return self._metadata

    def input_range_report(self, frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Report which entered values fall outside training ranges."""
        if not self.is_fitted:
            raise PreprocessingError("Preprocessing pipeline is not fitted.")
        metadata = self._metadata
        report: dict[str, dict[str, Any]] = {}
        for column in config.NUMERICAL_FEATURE_COLUMNS:
            if column not in frame.columns:
                continue
            rng = metadata.input_ranges[column]
            values = frame[column].dropna()
            out_of_low = values < rng["min"]
            out_of_high = values > rng["max"]
            report[column] = {
                "min": rng["min"],
                "max": rng["max"],
                "median": rng["median"],
                "out_of_range_low": bool(out_of_low.any()),
                "out_of_range_high": bool(out_of_high.any()),
                "out_of_range_count": int((out_of_low | out_of_high).sum()),
            }
        return report
