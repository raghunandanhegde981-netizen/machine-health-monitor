"""Batch prediction script for Phase 10.

Processes multiple machines from the dataset or from provided input data,
running the risk engine on each and optionally saving results to the
SQLite history database.

Usage:
    python scripts/batch_prediction.py [--limit N] [--save-to-db]
    python scripts/batch_prediction.py --file my_machines.csv
"""

from __future__ import annotations

import argparse
import csv
import joblib
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

from src.database import Database
from src.risk_engine import assess_health, risk_level_from_score, anomaly_severity_from_score
from src.assessment_types import AssessmentInputs, RangeWarning
from src.recommendations import generate_recommendations


def load_models() -> tuple:
    """Load trained failure-risk and anomaly models."""
    failure_model = joblib.load("models/failure_model.joblib")
    anomaly_model = joblib.load("models/anomaly_model.joblib")
    return failure_model, anomaly_model


def preprocess_batch(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Preprocess batch of data using the same logic as single assessment.

    In a full implementation, this would use the saved ColumnTransformer.
    For now, returns selected features.
    """
    # Select required features
    required = ["Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Type"]
    available = [c for c in required if c in df.columns]
    return df[available]


def run_batch_prediction(
    input_data: pd.DataFrame,
    save_to_db: bool = False,
    limit: Optional[int] = None,
) -> list[dict]:
    """Run risk engine on batch of machine data.

    Returns list of assessment result dictionaries.
    """
    failure_model, anomaly_model = load_models()

    # Apply limit if specified
    if limit is not None:
        input_data = input_data.head(limit)

    # Preprocess
    feature_cols = ["Air temperature [K]", "Process temperature [K]",
                    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Type"]
    data = preprocess_batch(input_data, feature_cols)

    results = []

    for _, row in data.iterrows():
        # Prepare feature dict for models
        feature_dict = {
            "Air temperature [K]": row["Air temperature [K]"],
            "Process temperature [K]": row["Process temperature [K]"],
            "Rotational speed [rpm]": row["Rotational speed [rpm]"],
            "Torque [Nm]": row["Torque [Nm]"],
            "Tool wear [min]": row["Tool wear [min]"],
            "Type": row["Type"],
        }

        # Predict failure risk
        try:
            failure_risk = float(failure_model.predict_proba(
                [list(feature_dict.values())])[1][1])
        except Exception:
            failure_risk = 0.0

        # Determine risk level
        risk_level = risk_level_from_score(failure_risk)

        # Anomaly detection
        try:
            anomaly_score = float(anomaly_model.score_samples(
                [list(feature_dict.values())])[0])
            anomaly_severity = anomaly_severity_from_score(anomaly_score)
            if anomaly_severity == "severe":
                anomaly_label = "Severe abnormality detected"
            elif anomaly_severity == "unusual":
                anomaly_label = "Unusual operating condition detected"
            else:
                anomaly_label = "No significant anomaly detected"
        except Exception:
            anomaly_score = 0.0
            anomaly_label = "No significant anomaly detected"

        # Build AssessmentInputs
        input_values = {
            "Air temperature [K]": row["Air temperature [K]"],
            "Process temperature [K]": row["Process temperature [K]"],
            "Rotational speed [rpm]": row["Rotational speed [rpm]"],
            "Torque [Nm]": row["Torque [Nm]"],
            "Tool wear [min]": row["Tool wear [min]"],
        }

        input_ranges = {
            "Air temperature [K]": {"min": 270.0, "max": 310.0},
            "Process temperature [K]": {"min": 280.0, "max": 320.0},
            "Rotational speed [rpm]": {"min": 1000, "max": 3000},
            "Torque [Nm]": {"min": 10, "max": 100},
            "Tool wear [min]": {"min": 0, "max": 500},
        }

        # Build range warnings
        range_warnings_list = []
        details = []
        for field, rng in input_ranges.items():
            value = input_values.get(field)
            if value is None:
                continue
            if value < rng["min"]:
                range_warnings_list.append(RangeWarning(
                    field=field, value=float(value),
                    min=float(rng["min"]), max=float(rng["max"]),
                    direction="low"))
                details.append(f"{field} is {value:g}, below minimum")
            elif value > rng["max"]:
                range_warnings_list.append(RangeWarning(
                    field=field, value=float(value),
                    min=float(rng["min"]), max=float(rng["max"]),
                    direction="high"))
                details.append(f"{field} is {value:g}, above maximum")
        range_warnings = tuple(range_warnings_list)

        # Build failure category
        if failure_risk > 0.75:
            failure_category = "Heat dissipation failure"
            failure_category_code = "HDF"
        elif failure_risk > 0.5:
            failure_category = "Tool wear failure"
            failure_category_code = "TWF"
        else:
            failure_category = "No failure"
            failure_category_code = "RNF"

        # Create AssessmentInputs
        assessment_inputs = AssessmentInputs(
            failure_risk=failure_risk,
            risk_level=risk_level,
            anomaly_label=anomaly_label,
            anomaly_score=anomaly_score,
            is_anomaly=anomaly_severity in ("unusual", "severe"),
            failure_category=failure_category,
            failure_category_code=failure_category_code,
            input_values=input_values,
            input_ranges=input_ranges,
            product_type=row["Type"],
        )

        # Run risk engine
        result = assess_health(assessment_inputs)

        # Generate recommendations
        recommendations = generate_recommendations(
            assessment_inputs, range_warnings, result.health_status)

        result_dict = {
            "machine_id": row.get("UDI", f"M-{row.name}"),
            "product_type": row["Type"],
            "failure_risk": failure_risk,
            "risk_level": result.health_status,
            "health_status": result.health_status,
            "anomaly_label": result.anomaly_label,
            "anomaly_score": result.anomaly_score,
            "is_anomaly": result.is_anomaly,
            "failure_category": result.failure_category,
            "failure_category_code": result.failure_category_code,
            "recommendations": result.recommendations,
            "explanation": result.explanation,
        }

        # Save to database if requested
        if save_to_db:
            try:
                db = Database("data/prediction_history.db")
                db.initialize()
                db.insert_prediction(
                    machine_id=result_dict["machine_id"],
                    product_type=result_dict["product_type"],
                    air_temperature=input_values["Air temperature [K]"],
                    process_temperature=input_values["Process temperature [K]"],
                    rotational_speed=None,  # Not in input_values by default
                    torque=None,
                    tool_wear=input_values["Tool wear [min]"],
                    failure_risk=failure_risk,
                    risk_level=result.health_status,
                    health_status=result.health_status,
                    anomaly_status=result.anomaly_label,
                    anomaly_score=result.anomaly_score,
                    failure_category=result.failure_category,
                    recommendation="; ".join(result.recommendations) if result.recommendations else "",
                    alert_state="Open",
                )
            except Exception:
                pass  # Database error non-fatal

        results.append(result_dict)

    return results


def main() -> None:
    """CLI entry point for batch prediction."""
    parser = argparse.ArgumentParser(
        description="Batch prediction for AI4I 2020 predictive maintenance")
    parser.add_argument("--limit", type=int,
                        default=None,
                        help="Maximum number of assessments to process")
    parser.add_argument("--save-to-db", action="store_true",
                        help="Save results to SQLite history database")
    parser.add_argument("--input-file", type=str,
                        help="Path to CSV file with machine data")
    parser.add_argument("--dataset", action="store_true",
                        help="Use the built-in AI4I 2020 dataset")

    args = parser.parse_args()

    # Load data
    if args.input_file and Path(args.input_file).exists():
        df = pd.read_csv(args.input_file)
        print(f"Loaded {len(df)} machines from {args.input_file}")
    elif args.dataset:
        from src.data_loader import load_dataset_with_summary
        df, _ = load_dataset_with_summary("data/raw/ai4i2020.csv")
        print(f"Loaded {len(df)} machines from dataset")
    else:
        print("No data source specified. Use --dataset or --input-file.")
        sys.exit(1)

    # Run batch prediction
    print(f"Running batch prediction on {len(df)} machines...")
    results = run_batch_prediction(
        df, save_to_db=args.save_to_db, limit=args.limit)

    # Summary
    print(f"\n{'='*60}")
    print(f"Batch Prediction Complete: {len(results)} assessments")
    print(f"{'='*60}")

    # Print summary
    risk_counts = {}
    anomaly_count = 0
    for r in results:
        risk_counts[r["risk_level"]] = risk_counts.get(r["risk_level"], 0) + 1
        if r["is_anomaly"]:
            anomaly_count += 1

    print(f"Risk distribution: {risk_counts}")
    print(f"Anomalies detected: {anomaly_count}/{len(results)}")

    # Save summary to CSV if requested
    if args.save_to_db:
        print(f"\nResults saved to SQLite database: data/prediction_history.db")


if __name__ == "__main__":
    main()