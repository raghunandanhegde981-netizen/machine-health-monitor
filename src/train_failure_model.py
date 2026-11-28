"""Train the Random Forest failure-risk classifier.

Implements reproducible supervised training on the AI4I 2020 dataset:

- Fixed random seed (42) for reproducibility.
- Stratified train-test split so both failure classes appear in train and test.
- Class imbalance handled with RandomForest class_weight='balanced'; the model
  prioritises recall over accuracy because missed failures are costlier.
- Leakage-free preprocessing shared with inference (fitted on train only).
- Metrics: precision, recall, F1-score, ROC-AUC, PR-AUC, confusion matrix.
- Saved model, preprocessing artifacts, metrics JSON, model metadata JSON, and
  confusion matrix PNG.

Accuracy is reported alongside other metrics but never presented as the sole
measure of model quality.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from app import config
from src.data_loader import DatasetError, load_dataset_with_summary
from src.preprocessing import (
    CATEGORY_UNSPECIFIED,
    PreprocessingError,
    PreprocessingPipeline,
    add_failure_category_column,
)

LOGGER = logging.getLogger(config.APP_LOGGER_NAME)

CLASS_LABELS = (0, 1)
CLASS_LABEL_NAMES = {0: "No failure", 1: "Failure"}


def _plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    path: Path,
) -> None:
    """Save a static confusion-matrix heatmap as PNG."""
    fig, ax = plt.subplots(figsize=(5, 4), dpi=120)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix",
    )
    thresh = cm.max() / 2.0 if cm.size else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if int(cm[i, j]) > thresh else "black",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute threshold-dependent and threshold-independent classification metrics."""
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        roc_auc = None
    try:
        pr_auc = float(average_precision_score(y_true, y_score))
    except ValueError:
        pr_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    tn, fp, fn, tp = cm.ravel().tolist()

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "confusion_matrix": {
            "labels": CLASS_LABEL_NAMES,
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "matrix": cm.tolist(),
        },
        "support": {
            "no_failure": int((y_true == 0).sum()),
            "failure": int((y_true == 1).sum()),
        },
    }


def train_failure_model(
    *,
    dataset_path: str | Path | None = None,
    test_size: float = 0.2,
    random_seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Train and persist the Random Forest failure-risk classifier.

    Returns a dictionary with the training metrics and artifact paths.
    """
    config.ensure_runtime_directories()

    try:
        frame, summary = load_dataset_with_summary(dataset_path)
    except DatasetError as exc:
        LOGGER.error("Dataset loading failed during training: %s", exc)
        raise

    # failure_category is informational only; Machine failure remains the target.
    enriched = add_failure_category_column(frame)

    feature_columns = list(config.INPUT_FEATURE_COLUMNS)
    missing = [col for col in feature_columns if col not in enriched.columns]
    if missing:
        raise PreprocessingError(
            "Training data is missing required input columns: " + ", ".join(missing)
        )

    X = enriched[feature_columns]
    y = enriched[config.TARGET_COLUMN].astype(int)

    if y.nunique() < 2:
        raise PreprocessingError(
            "The target must contain both classes (0 and 1) for training."
        )

    # Stratified split keeps the rare failure class represented in both folds.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )
    LOGGER.info(
        "Stratified split: train=%s rows (%s failures), test=%s rows (%s failures)",
        len(X_train),
        int((y_train == 1).sum()),
        len(X_test),
        int((y_test == 1).sum()),
    )

    # Fit preprocessing on training data only, then transform both folds.
    pipeline = PreprocessingPipeline()
    X_train_processed = pipeline.fit_transform(X_train.assign(**{config.TARGET_COLUMN: y_train}))
    # Re-attach target so transform does not leak it; transform only reads inputs.
    X_test_with_target = X_test.assign(**{config.TARGET_COLUMN: y_test})
    X_test_processed = pipeline.transform(X_test_with_target)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=-1,
    )
    model.fit(X_train_processed, y_train)

    y_pred = model.predict(X_test_processed)
    y_score = model.predict_proba(X_test_processed)[:, 1]

    metrics = _compute_metrics(np.asarray(y_test), y_pred, y_score)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = config.FAILURE_MODEL_PATH
    joblib.dump(model, model_path)
    pipeline.save(config.MODELS_DIR)

    cm = np.array(metrics["confusion_matrix"]["matrix"], dtype=int)
    class_names = [CLASS_LABEL_NAMES[label] for label in CLASS_LABELS]
    _plot_confusion_matrix(cm, class_names, config.CONFUSION_MATRIX_PATH)

    trained_at = datetime.now(timezone.utc).isoformat()
    model_metadata: dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "model_file": str(model_path.relative_to(config.PROJECT_ROOT)),
        "trained_at_utc": trained_at,
        "random_seed": int(random_seed),
        "dataset_source": summary.source_path,
        "dataset_records": int(summary.rows),
        "dataset_columns": int(summary.columns),
        "test_size": float(test_size),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "target_column": config.TARGET_COLUMN,
        "target_distribution": {
            "no_failure": int((y == 0).sum()),
            "failure": int((y == 1).sum()),
        },
        "train_target_distribution": {
            "no_failure": int((y_train == 0).sum()),
            "failure": int((y_train == 1).sum()),
        },
        "test_target_distribution": {
            "no_failure": int((y_test == 0).sum()),
            "failure": int((y_test == 1).sum()),
        },
        "feature_columns": feature_columns,
        "encoded_feature_names": pipeline.metadata().encoded_feature_names,
        "input_ranges": pipeline.metadata().input_ranges,
        "product_types": pipeline.metadata().product_types,
        "class_weight": "balanced",
        "metrics": metrics,
        "artifact_paths": {
            "failure_model": str(model_path.relative_to(config.PROJECT_ROOT)),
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
            "model_metrics": str(
                config.MODEL_METRICS_PATH.relative_to(config.PROJECT_ROOT)
            ),
            "confusion_matrix": str(
                config.CONFUSION_MATRIX_PATH.relative_to(config.PROJECT_ROOT)
            ),
        },
    }
    config.MODEL_METADATA_PATH.write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )
    config.MODEL_METRICS_PATH.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    LOGGER.info(
        "Failure model trained: precision=%.4f recall=%.4f f1=%.4f roc_auc=%s pr_auc=%s",
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
        metrics["roc_auc"],
        metrics["pr_auc"],
    )
    return {
        "metrics": metrics,
        "metadata": model_metadata,
        "model_path": model_path,
        "pipeline": pipeline,
        "model": model,
    }


if __name__ == "__main__":
    from src.logging_config import configure_logging

    configure_logging()
    result = train_failure_model()
    print("Failure model training complete.")
    print(json.dumps(result["metrics"], indent=2))
