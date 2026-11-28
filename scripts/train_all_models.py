"""Command to retrain all machine-health models end to end.

Trains:
1. Random Forest failure-risk classifier.
2. Isolation Forest anomaly detector (Phase 5).

Run this script whenever you want to regenerate all model artifacts from the
validated dataset:

    python scripts\train_all_models.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from src.logging_config import configure_logging  # noqa: E402

configure_logging()
LOGGER = logging.getLogger(config.APP_LOGGER_NAME)


def main() -> int:
    """Train every model in deterministic order."""
    try:
        config.ensure_runtime_directories()
    except OSError as exc:
        print(f"ERROR: Could not create runtime folders: {exc}")
        return 1

    try:
        from src.train_failure_model import train_failure_model  # noqa: PLC0415
    except ImportError as exc:
        print(f"ERROR: Failure-model trainer could not be imported: {exc}")
        return 1

    print("Training Random Forest failure-risk classifier...")
    try:
        result = train_failure_model()
    except Exception:
        LOGGER.exception("Failure-model training failed")
        print("ERROR: Failure-model training failed. Review logs/app.log.")
        return 1

    metrics = result["metrics"]
    print("Failure model trained.")
    print(
        f"  Precision: {metrics['precision']:.4f}"
    )
    print(
        f"  Recall:    {metrics['recall']:.4f}"
    )
    print(
        f"  F1-score:  {metrics['f1_score']:.4f}"
    )
    print(
        f"  ROC-AUC:   {metrics['roc_auc'] if metrics['roc_auc'] is not None else 'n/a'}"
    )
    print(
        f"  PR-AUC:    {metrics['pr_auc'] if metrics['pr_auc'] is not None else 'n/a'}"
    )
    print(
        f"  Test failures: {metrics['support']['failure']}"
        f" / {metrics['support']['no_failure'] + metrics['support']['failure']}"
    )
    print(f"  Model saved: {result['model_path'].relative_to(config.PROJECT_ROOT)}")

    # Phase 5: anomaly detection training.
    try:
        from src.anomaly_detection import train_anomaly_model  # noqa: PLC0415
    except ImportError as exc:
        print(
            "WARNING: Anomaly-model trainer not available yet: "
            f"{exc}. Failure model training completed."
        )
        print("Run Phase 5 to complete anomaly-model training.")
        return 0

    print("\nTraining Isolation Forest anomaly detector...")
    try:
        anomaly_result = train_anomaly_model(
            dataset_path=config.DATASET_PATH,
            preprocessing_pipeline=result["pipeline"],
        )
    except Exception:
        LOGGER.exception("Anomaly-model training failed")
        print("ERROR: Anomaly-model training failed. Review logs/app.log.")
        return 1
    print("Anomaly model trained.")
    training_stats = anomaly_result["metadata"]["training_stats"]
    print(
        f"  Contamination: {anomaly_result['metadata']['contamination']:.4f}"
    )
    print(
        f"  Anomaly records: {training_stats['anomaly_count']}"
        f" / {training_stats['total_records']}"
    )
    print(
        f"  Model saved: {anomaly_result['metadata']['model_file']}"
    )

    print("\nAll model training complete.")
    print(f"Metadata: {config.MODEL_METADATA_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"Metrics:  {config.MODEL_METRICS_PATH.relative_to(config.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
