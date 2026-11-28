"""Machine Health Monitor — Simple, column-transparent Streamlit interface."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Machine Health Monitor",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app import config  # noqa: E402
from app.ui_components import (  # noqa: E402
    inject_global_styles,
    render_action_list,
    render_banner,
    render_brand,
    render_column_hint,
    render_empty_state,
    render_footer,
    render_metric_card,
    render_page_header,
    render_panel_header,
    render_section_title,
    render_status_card,
)
from reports.analytics import AnalyticsEngine, generate_text_report  # noqa: E402
from src.anomaly_detection import AnomalyError, load_anomaly_model, score_anomaly  # noqa: E402
from src.assessment_types import AssessmentInputs, AssessmentResult  # noqa: E402
from src.data_loader import DatasetError, DatasetSummary, load_dataset_with_summary  # noqa: E402
from src.database import Database, DatabaseError  # noqa: E402
from src.logging_config import configure_logging  # noqa: E402
from src.preprocessing import PreprocessingPipeline  # noqa: E402
from src.risk_engine import assess_health, risk_level_from_score  # noqa: E402

LOGGER = configure_logging(config.LOG_LEVEL)

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("streamlit", "1.39.0"),
    ("pandas", "2.2.3"),
    ("numpy", "2.1.2"),
    ("scikit-learn", "1.5.2"),
    ("plotly", "5.24.1"),
    ("joblib", "1.4.2"),
    ("pytest", "8.3.3"),
)

HEALTH_TONES = {
    "Normal": "ready",
    "Watch": "watch",
    "Warning": "watch",
    "Critical": "error",
}

PRESETS: dict[str, dict[str, Any]] = {
    "Normal Baseline": {
        "machine_id": "M-101",
        "product_type": "L",
        "air_temp": 300.1,
        "process_temp": 310.1,
        "speed": 1503.0,
        "torque": 40.1,
        "tool_wear": 107.0,
    },
    "High Wear & Torque": {
        "machine_id": "M-204",
        "product_type": "L",
        "air_temp": 302.5,
        "process_temp": 312.0,
        "speed": 1350.0,
        "torque": 64.5,
        "tool_wear": 225.0,
    },
    "Unusual / Overheating": {
        "machine_id": "M-309",
        "product_type": "H",
        "air_temp": 304.2,
        "process_temp": 313.5,
        "speed": 2780.0,
        "torque": 75.0,
        "tool_wear": 248.0,
    },
}

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str, str]] = {
    "Type": (
        "Product Quality Variant",
        "Category (L / M / H)",
        "Product quality grade: L (Low, ~60%), M (Medium, ~30%), or H (High, ~10%).",
    ),
    "Air temperature [K]": (
        "Air Temperature",
        "Kelvin (K)",
        "Ambient air temperature around the machine (~295–305 K, or 22–32 °C).",
    ),
    "Process temperature [K]": (
        "Process Temperature",
        "Kelvin (K)",
        "Operating process temperature (~306–314 K, typically ~10 K above air temp).",
    ),
    "Rotational speed [rpm]": (
        "Rotational Speed",
        "RPM",
        "Spindle rotational speed calculated from power and torque (~1,168–2,886 rpm).",
    ),
    "Torque [Nm]": (
        "Torque",
        "Newton-meters (Nm)",
        "Rotational force applied on the spindle (~3.8–76.6 Nm).",
    ),
    "Tool wear [min]": (
        "Tool Wear",
        "Minutes (min)",
        "Cumulative operating wear time on the cutting tool (0–253 min).",
    ),
}


@dataclass(frozen=True)
class PackageStatus:
    name: str
    minimum: str
    installed: str | None
    ok: bool


@dataclass(frozen=True)
class SetupCheck:
    title: str
    status: str
    detail: str
    tone: str


def _parse_version(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in version.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _installed_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _package_statuses() -> tuple[PackageStatus, ...]:
    items: list[PackageStatus] = []
    for name, minimum in REQUIRED_PACKAGES:
        installed = _installed_version(name)
        ok = installed is not None and _parse_version(installed) >= _parse_version(minimum)
        items.append(PackageStatus(name=name, minimum=minimum, installed=installed, ok=ok))
    return tuple(items)


def _check_python() -> SetupCheck:
    version = platform.python_version()
    major, minor = sys.version_info[:2]
    if (major, minor) == (3, 11):
        return SetupCheck("Python runtime", "Ready", f"Python {version} (tested 3.11 target).", "ready")
    if (major, minor) > (3, 11):
        return SetupCheck("Python runtime", "Review", f"Python {version} running (3.11 tested).", "watch")
    return SetupCheck("Python runtime", "Action needed", f"Python {version} is below 3.11.", "error")


def _check_libraries(packages: tuple[PackageStatus, ...]) -> SetupCheck:
    issues = [pkg.name for pkg in packages if not pkg.ok]
    if not issues:
        return SetupCheck("Core libraries", "Ready", "All required packages are installed.", "ready")
    return SetupCheck(
        "Core libraries",
        "Action needed",
        f"Packages needing update: {', '.join(issues)}.",
        "error",
    )


def _directory_is_writable(directory: Path) -> bool:
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".write_test_", delete=True):
            return True
    except OSError:
        return False


def _check_folders() -> SetupCheck:
    try:
        config.ensure_runtime_directories()
    except OSError as exc:
        LOGGER.exception("Runtime directories could not be created")
        return SetupCheck("Project folders", "Action needed", f"Could not create folders: {exc}", "error")
    unwritable = [
        str(d.relative_to(config.PROJECT_ROOT))
        for d in config.RUNTIME_DIRECTORIES
        if not _directory_is_writable(d)
    ]
    if unwritable:
        return SetupCheck("Project folders", "Action needed", f"Not writable: {', '.join(unwritable)}.", "error")
    return SetupCheck("Project folders", "Ready", "Data, models, reports, and logs folders ready.", "ready")


@st.cache_data(show_spinner=False)
def _load_validated_dataset() -> tuple[pd.DataFrame | None, DatasetSummary | None, str | None]:
    try:
        frame, summary = load_dataset_with_summary()
        return frame, summary, None
    except DatasetError as exc:
        return None, None, str(exc)
    except Exception as exc:  # pragma: no cover
        LOGGER.exception("Unexpected error loading dataset")
        return None, None, f"Dataset load failed: {exc}"


@st.cache_resource(show_spinner=False)
def _load_ml_artifacts() -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        "ready": False,
        "error": None,
        "failure_model": None,
        "pipeline": None,
        "anomaly_model": None,
        "anomaly_metadata": None,
        "model_metadata": None,
        "metrics": None,
    }
    try:
        if not config.FAILURE_MODEL_PATH.exists():
            artifacts["error"] = "Failure model missing. Run: python scripts/train_all_models.py"
            return artifacts
        if not config.ANOMALY_MODEL_PATH.exists():
            artifacts["error"] = "Anomaly model missing. Run: python scripts/train_all_models.py"
            return artifacts

        artifacts["failure_model"] = joblib.load(config.FAILURE_MODEL_PATH)
        anomaly_model, pipeline, anomaly_metadata = load_anomaly_model()
        artifacts["anomaly_model"] = anomaly_model
        artifacts["pipeline"] = pipeline
        artifacts["anomaly_metadata"] = anomaly_metadata

        if config.MODEL_METADATA_PATH.exists():
            artifacts["model_metadata"] = json.loads(config.MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        if config.MODEL_METRICS_PATH.exists():
            artifacts["metrics"] = json.loads(config.MODEL_METRICS_PATH.read_text(encoding="utf-8"))
        artifacts["ready"] = True
        return artifacts
    except (AnomalyError, Exception) as exc:
        LOGGER.exception("Could not load trained models")
        artifacts["error"] = str(exc)
        return artifacts


def _init_database() -> Database:
    db = Database(str(config.DATABASE_PATH))
    db.initialize()
    return db


def _assess_dataframe(df: pd.DataFrame, artifacts: dict[str, Any]) -> list[tuple[dict[str, Any], AssessmentResult]]:
    """Run failure classifier, anomaly detector, and risk engine on a DataFrame."""
    pipeline: PreprocessingPipeline = artifacts["pipeline"]
    failure_model = artifacts["failure_model"]
    anomaly_model = artifacts["anomaly_model"]
    anomaly_metadata = artifacts["anomaly_metadata"]

    feature_cols = list(config.INPUT_FEATURE_COLUMNS)
    input_df = df[feature_cols].copy()
    X_processed = pipeline.transform(
        input_df.assign(**{config.TARGET_COLUMN: np.zeros(len(input_df), dtype=int)})
    )
    failure_probs = failure_model.predict_proba(X_processed)[:, 1]
    anomaly_results = score_anomaly(anomaly_model, pipeline, anomaly_metadata, input_df)
    input_ranges = pipeline.metadata().input_ranges

    assessed: list[tuple[dict[str, Any], AssessmentResult]] = []
    for idx, (_, row) in enumerate(df.iterrows()):
        failure_risk = float(failure_probs[idx])
        risk_level = risk_level_from_score(failure_risk)
        anom = anomaly_results[idx]
        input_values = {col: float(row[col]) for col in config.NUMERICAL_FEATURE_COLUMNS}
        inputs = AssessmentInputs(
            failure_risk=failure_risk,
            risk_level=risk_level,
            anomaly_label=anom.anomaly_label,
            anomaly_score=anom.anomaly_score,
            is_anomaly=anom.is_anomaly,
            failure_category="No failure",
            failure_category_code=None,
            input_values=input_values,
            input_ranges=input_ranges,
            product_type=str(row["Type"]),
        )
        assessed.append((row.to_dict(), assess_health(inputs)))
    return assessed


def _save_assessment_to_db(db: Database, machine_id: str, row: dict[str, Any], result: AssessmentResult) -> int:
    alert_state = "Open" if result.health_status in ("Warning", "Critical") else "Resolved"
    return db.insert_prediction(
        machine_id=machine_id,
        product_type=str(row["Type"]),
        air_temperature=float(row["Air temperature [K]"]),
        process_temperature=float(row["Process temperature [K]"]),
        rotational_speed=float(row["Rotational speed [rpm]"]),
        torque=float(row["Torque [Nm]"]),
        tool_wear=float(row["Tool wear [min]"]),
        failure_risk=result.failure_risk,
        risk_level=result.risk_level,
        health_status=result.health_status,
        anomaly_status=result.anomaly_label,
        anomaly_score=result.anomaly_score,
        failure_category=result.failure_category,
        recommendation=" | ".join(result.recommendations),
        alert_state=alert_state,
    )


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["input_machine_id"] = preset["machine_id"]
    st.session_state["input_product_type"] = preset["product_type"]
    st.session_state["input_air_temp"] = float(preset["air_temp"])
    st.session_state["input_process_temp"] = float(preset["process_temp"])
    st.session_state["input_speed"] = float(preset["speed"])
    st.session_state["input_torque"] = float(preset["torque"])
    st.session_state["input_tool_wear"] = float(preset["tool_wear"])


def _init_form_defaults(ranges: dict[str, dict[str, float]]) -> None:
    defaults = {
        "input_machine_id": "M-101",
        "input_product_type": "L",
        "input_air_temp": float(ranges.get("Air temperature [K]", {}).get("median", 300.1)),
        "input_process_temp": float(ranges.get("Process temperature [K]", {}).get("median", 310.1)),
        "input_speed": float(ranges.get("Rotational speed [rpm]", {}).get("median", 1503.0)),
        "input_torque": float(ranges.get("Torque [Nm]", {}).get("median", 40.1)),
        "input_tool_wear": float(ranges.get("Tool wear [min]", {}).get("median", 107.0)),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _render_sidebar(
    foundation_tone: str,
    dataset_summary: DatasetSummary | None,
    artifacts: dict[str, Any],
    db_count: int,
) -> str:
    with st.sidebar:
        render_brand(config.APP_NAME, config.APP_TAGLINE, config.APP_VERSION)
        st.divider()
        page = st.radio(
            "Workspace",
            [
                "1. Check a Machine",
                "2. Batch CSV Check",
                "3. History & Alerts",
                "4. Columns, Data & Models",
            ],
            index=0,
        )
        st.divider()
        st.markdown("**System status**")
        if foundation_tone == "ready" and artifacts.get("ready") and dataset_summary is not None:
            st.success("Ready — models & data loaded")
        elif foundation_tone == "error":
            st.error("Setup needs attention")
        else:
            st.warning("Partial setup — check Page 4")

        st.caption(
            f"Dataset: {dataset_summary.rows:,} rows" if dataset_summary else "Dataset: not loaded"
        )
        st.caption(
            "Models: RF + Isolation Forest" if artifacts.get("ready") else "Models: not ready"
        )
        st.caption(f"Saved assessments: {db_count}")

        st.divider()
        st.markdown("**Health status guide**")
        st.caption("🟢 **Normal** — Low risk (<20%), normal pattern")
        st.caption("🟡 **Watch** — Moderate risk or unusual condition")
        st.caption("🟠 **Warning** — High risk (50–74%) or combined flags")
        st.caption("🔴 **Critical** — Critical risk (≥75%) or severe anomaly")
    return page


def _render_single_check_page(artifacts: dict[str, Any], db: Database) -> None:
    render_section_title(
        "Check a single machine",
        "Enter the 6 operating features below (or pick a quick preset) to inspect failure risk, anomalies, and next steps.",
    )
    if not artifacts.get("ready"):
        render_empty_state(
            "Models not loaded",
            artifacts.get("error") or "Train models first with python scripts/train_all_models.py.",
        )
        return

    pipeline: PreprocessingPipeline = artifacts["pipeline"]
    ranges = pipeline.metadata().input_ranges
    _init_form_defaults(ranges)

    st.markdown("**Quick-fill test presets:**")
    pcols = st.columns(3)
    for col, preset_name in zip(pcols, PRESETS):
        with col:
            if st.button(preset_name, use_container_width=True):
                _apply_preset(preset_name)
                st.rerun()

    st.write("")
    c1, c2, c3 = st.columns(3)

    with c1:
        render_panel_header("1. Machine & Quality", "Identifier and product quality grade.")
        machine_id = st.text_input("Machine ID", key="input_machine_id")
        render_column_hint("Product ID / Label", "Custom tag for tracking in History")
        product_type = st.selectbox(
            "Product Quality Variant",
            options=list(config.PRODUCT_TYPES),
            format_func=lambda code: f"{code} — {config.PRODUCT_TYPE_LABELS[code]}",
            key="input_product_type",
        )
        render_column_hint("Type", "Allowed values: L, M, or H")

    with c2:
        render_panel_header("2. Thermal Conditions", "Ambient and internal process temperatures.")
        air_rng = ranges.get("Air temperature [K]", {"min": 295.3, "max": 304.5})
        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=360.0,
            step=0.5,
            key="input_air_temp",
        )
        render_column_hint(
            "Air temperature [K]",
            f"{air_temp - 273.15:.1f} °C · Normal: {air_rng['min']:.1f}–{air_rng['max']:.1f} K",
        )

        proc_rng = ranges.get("Process temperature [K]", {"min": 305.7, "max": 313.8})
        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=370.0,
            step=0.5,
            key="input_process_temp",
        )
        render_column_hint(
            "Process temperature [K]",
            f"{process_temp - 273.15:.1f} °C (ΔT {process_temp - air_temp:+.1f} K) · Normal: {proc_rng['min']:.1f}–{proc_rng['max']:.1f} K",
        )

    with c3:
        render_panel_header("3. Speed, Load & Wear", "Mechanical operating measurements.")
        spd_rng = ranges.get("Rotational speed [rpm]", {"min": 1168.0, "max": 2886.0})
        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=500.0,
            max_value=4000.0,
            step=10.0,
            key="input_speed",
        )
        render_column_hint(
            "Rotational speed [rpm]",
            f"Normal: {spd_rng['min']:.0f}–{spd_rng['max']:.0f} rpm",
        )

        trq_rng = ranges.get("Torque [Nm]", {"min": 3.8, "max": 76.6})
        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=120.0,
            step=0.5,
            key="input_torque",
        )
        render_column_hint(
            "Torque [Nm]",
            f"Normal: {trq_rng['min']:.1f}–{trq_rng['max']:.1f} Nm",
        )

        tw_rng = ranges.get("Tool wear [min]", {"min": 0.0, "max": 253.0})
        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0.0,
            max_value=400.0,
            step=5.0,
            key="input_tool_wear",
        )
        render_column_hint(
            "Tool wear [min]",
            f"Normal: {tw_rng['min']:.0f}–{tw_rng['max']:.0f} min",
        )

    bcol1, bcol2 = st.columns([2, 1])
    with bcol1:
        save_to_db = st.checkbox("Save this check to History & Alerts", value=True)
    with bcol2:
        run_check = st.button("Check Machine Health", type="primary", use_container_width=True)

    if run_check:
        input_df = pd.DataFrame(
            [
                {
                    "Type": product_type,
                    "Air temperature [K]": air_temp,
                    "Process temperature [K]": process_temp,
                    "Rotational speed [rpm]": rotational_speed,
                    "Torque [Nm]": torque,
                    "Tool wear [min]": tool_wear,
                }
            ]
        )
        row_dict, result = _assess_dataframe(input_df, artifacts)[0]
        clean_id = machine_id.strip() or "Unknown"
        st.session_state["last_single_assessment"] = (clean_id, row_dict, result)
        if save_to_db:
            try:
                row_id = _save_assessment_to_db(db, clean_id, row_dict, result)
                st.toast(f"Saved check #{row_id} for {clean_id}.")
            except DatabaseError as exc:
                st.warning(f"Computed result, but could not save to database: {exc}")

    if "last_single_assessment" in st.session_state:
        mid, row_dict, result = st.session_state["last_single_assessment"]
        st.divider()
        render_banner(
            f"Machine {mid} · Health Status: {result.health_status}",
            result.explanation,
            tone=HEALTH_TONES.get(result.health_status, "info"),
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Health Status", result.health_status, f"Risk band: {result.risk_level}")
        with m2:
            render_metric_card("Failure Risk", f"{result.failure_risk:.1%}", "Random Forest probability")
        with m3:
            render_metric_card("Anomaly Score", f"{result.anomaly_score:.2f}", result.anomaly_label)
        with m4:
            render_metric_card("Range Warnings", str(len(result.range_warnings)), "Values outside training bounds")

        st.write("")
        out_col1, out_col2 = st.columns([1.2, 1])
        with out_col1:
            recs = list(result.recommendations) or [
                "No immediate maintenance action needed; continue routine monitoring."
            ]
            render_action_list("Recommended Next Steps", recs)

        with out_col2:
            summary_rows = [
                {
                    "Feature Column": "Type",
                    "Value": f"{row_dict['Type']} ({config.PRODUCT_TYPE_LABELS[row_dict['Type']]})",
                    "Training Range": "L, M, H",
                    "Check": "OK",
                }
            ]
            for col in config.NUMERICAL_FEATURE_COLUMNS:
                val = float(row_dict[col])
                rng = ranges[col]
                status = "OK" if rng["min"] <= val <= rng["max"] else ("Low" if val < rng["min"] else "High")
                summary_rows.append(
                    {
                        "Feature Column": col,
                        "Value": f"{val:g}",
                        "Training Range": f"{rng['min']:g} – {rng['max']:g}",
                        "Check": status,
                    }
                )
            st.markdown("**Submitted Feature Values vs. Normal Range**")
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


def _render_batch_page(artifacts: dict[str, Any], dataset_frame: pd.DataFrame | None, db: Database) -> None:
    render_section_title(
        "Batch CSV check",
        "Score many machines at once from a CSV file or test on a sample of the AI4I 2020 dataset.",
    )
    if not artifacts.get("ready"):
        render_empty_state(
            "Models not loaded",
            artifacts.get("error") or "Train models first with python scripts/train_all_models.py.",
        )
        return

    sample_template = pd.DataFrame(
        [
            {
                "Product ID": "M-101",
                "Type": "L",
                "Air temperature [K]": 300.1,
                "Process temperature [K]": 310.1,
                "Rotational speed [rpm]": 1503,
                "Torque [Nm]": 40.1,
                "Tool wear [min]": 107,
            },
            {
                "Product ID": "M-204",
                "Type": "M",
                "Air temperature [K]": 302.5,
                "Process temperature [K]": 312.0,
                "Rotational speed [rpm]": 1350,
                "Torque [Nm]": 64.5,
                "Tool wear [min]": 225,
            },
        ]
    )

    with st.expander("Required CSV columns & sample template", expanded=True):
        st.markdown(
            "Your CSV must include these **6 exact feature columns** (plus an optional `Product ID` column):"
        )
        col_guide = pd.DataFrame(
            [
                {
                    "Exact CSV Column": col,
                    "Meaning": FEATURE_DESCRIPTIONS[col][0],
                    "Unit / Allowed Values": FEATURE_DESCRIPTIONS[col][1],
                }
                for col in config.INPUT_FEATURE_COLUMNS
            ]
        )
        st.dataframe(col_guide, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Sample CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="machine_batch_template.csv",
            mime="text/csv",
        )

    c1, c2 = st.columns(2)
    with c1:
        uploaded = st.file_uploader("Upload your CSV file", type=["csv"])
    with c2:
        sample_n = st.slider("Or test using dataset sample rows", 5, 100, 20)
        save_batch = st.checkbox("Save scored rows to History & Alerts", value=False)

    if st.button("Run Batch Check", type="primary"):
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif dataset_frame is not None:
            batch_df = dataset_frame.sample(n=min(sample_n, len(dataset_frame)), random_state=config.RANDOM_SEED)
        else:
            st.warning("Please upload a CSV file first.")
            return

        missing = [c for c in config.INPUT_FEATURE_COLUMNS if c not in batch_df.columns]
        if missing:
            st.warning(f"Missing required CSV columns: {', '.join(missing)}")
            return

        assessed = _assess_dataframe(batch_df, artifacts)
        out_rows = []
        for idx, (row_dict, res) in enumerate(assessed):
            mid = str(row_dict.get("Product ID") or row_dict.get("UDI") or f"BATCH-{idx + 1}")
            if save_batch:
                try:
                    _save_assessment_to_db(db, mid, row_dict, res)
                except DatabaseError:
                    pass
            out_rows.append(
                {
                    "Machine ID": mid,
                    "Product Quality (Type)": row_dict["Type"],
                    "Air Temp [K]": round(float(row_dict["Air temperature [K]"]), 2),
                    "Process Temp [K]": round(float(row_dict["Process temperature [K]"]), 2),
                    "Speed [rpm]": round(float(row_dict["Rotational speed [rpm]"]), 1),
                    "Torque [Nm]": round(float(row_dict["Torque [Nm]"]), 2),
                    "Tool Wear [min]": round(float(row_dict["Tool wear [min]"]), 1),
                    "Failure Risk (%)": round(res.failure_risk * 100.0, 1),
                    "Risk Level": res.risk_level,
                    "Health Status": res.health_status,
                    "Anomaly Score": round(res.anomaly_score, 3),
                    "Anomaly Finding": res.anomaly_label,
                    "Recommended Action": res.recommendations[0] if res.recommendations else "Routine monitoring",
                }
            )

        res_df = pd.DataFrame(out_rows)
        st.session_state["last_batch_df"] = res_df
        if save_batch:
            st.success(f"Scored {len(res_df)} machines and saved to History.")

    if "last_batch_df" in st.session_state:
        res_df = st.session_state["last_batch_df"]
        counts = res_df["Health Status"].value_counts().to_dict()
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Total Scored", str(len(res_df)), "Machines evaluated")
        with m2:
            render_metric_card("Normal", str(counts.get("Normal", 0)), "Healthy operation")
        with m3:
            render_metric_card("Watch / Warning", str(counts.get("Watch", 0) + counts.get("Warning", 0)), "Needs attention")
        with m4:
            render_metric_card("Critical", str(counts.get("Critical", 0)), "Immediate inspection")

        st.write("")
        st.dataframe(res_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Scored Results (.csv)",
            data=res_df.to_csv(index=False).encode("utf-8"),
            file_name="machine_health_batch_results.csv",
            mime="text/csv",
        )


def _render_history_page(db: Database) -> None:
    render_section_title(
        "History & alerts",
        "All saved machine assessments with clear column labels, status filters, and alert resolution.",
    )
    f1, f2, f3 = st.columns(3)
    with f1:
        hs_filter = st.selectbox("Health Status", ["All", "Normal", "Watch", "Warning", "Critical"])
    with f2:
        rl_filter = st.selectbox("Risk Level", ["All", "Low", "Moderate", "High", "Critical"])
    with f3:
        as_filter = st.selectbox("Alert State", ["All", "Open", "Acknowledged", "Resolved"])

    rows = db.get_recent(
        limit=100,
        health_status=None if hs_filter == "All" else hs_filter,
        risk_level=None if rl_filter == "All" else rl_filter,
        alert_state=None if as_filter == "All" else as_filter,
    )
    if not rows:
        render_empty_state(
            "No saved checks match your filter",
            "Run a check in '1. Check a Machine' or '2. Batch CSV Check' with saving enabled.",
        )
        return

    raw_df = pd.DataFrame(rows)
    if "failure_risk" in raw_df.columns:
        raw_df["failure_risk"] = (raw_df["failure_risk"].astype(float) * 100.0).round(1)
    if "anomaly_score" in raw_df.columns:
        raw_df["anomaly_score"] = raw_df["anomaly_score"].astype(float).round(3)

    display_df = raw_df.rename(
        columns={
            "id": "Record ID",
            "created_at": "Timestamp (UTC)",
            "machine_id": "Machine ID",
            "product_type": "Product Quality (Type)",
            "air_temperature": "Air Temp [K]",
            "process_temperature": "Process Temp [K]",
            "rotational_speed": "Speed [rpm]",
            "torque": "Torque [Nm]",
            "tool_wear": "Tool Wear [min]",
            "failure_risk": "Failure Risk (%)",
            "risk_level": "Risk Level",
            "health_status": "Health Status",
            "anomaly_status": "Anomaly Finding",
            "anomaly_score": "Anomaly Score",
            "failure_category": "Failure Category",
            "recommendation": "Recommended Actions",
            "alert_state": "Alert State",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    with st.expander("Update an alert state", expanded=False):
        u1, u2, u3 = st.columns([1, 1, 1])
        with u1:
            selected_id = st.selectbox("Record ID", options=[r["id"] for r in rows])
        with u2:
            new_state = st.selectbox("New Alert State", options=["Open", "Acknowledged", "Resolved"])
        with u3:
            st.write("")
            st.write("")
            if st.button("Save Alert State"):
                with sqlite3.connect(str(config.DATABASE_PATH)) as conn:
                    conn.execute(
                        "UPDATE prediction_history SET alert_state = ? WHERE id = ?",
                        (new_state, int(selected_id)),
                    )
                    conn.commit()
                st.success(f"Record #{selected_id} updated to {new_state}.")
                st.rerun()


def _render_reference_page(
    env_checks: tuple[SetupCheck, ...],
    packages: tuple[PackageStatus, ...],
    dataset_frame: pd.DataFrame | None,
    dataset_summary: DatasetSummary | None,
    dataset_error: str | None,
    artifacts: dict[str, Any],
    db_count: int,
) -> None:
    render_section_title(
        "Feature & column guide",
        "Complete glossary of every input feature, dataset column, failure code, and output column used in this project.",
    )

    ranges = dataset_summary.numerical_ranges if dataset_summary else {}
    input_rows = []
    for col in config.INPUT_FEATURE_COLUMNS:
        label, unit, desc = FEATURE_DESCRIPTIONS[col]
        if col in ranges:
            rng = ranges[col]
            range_str = f"{rng['min']:g} to {rng['max']:g} (median {rng['median']:g})"
        else:
            range_str = "L, M, or H"
        input_rows.append(
            {
                "Exact Column Name": col,
                "Display Label": label,
                "Unit / Values": unit,
                "Training Range": range_str,
                "What It Means": desc,
            }
        )
    st.markdown("**1. Model Input Features (6 Columns)**")
    st.dataframe(pd.DataFrame(input_rows), use_container_width=True, hide_index=True)

    dataset_only_rows = [
        {"Column": "UDI", "Role": "Identifier (Excluded from model)", "Meaning": "Unique row index (1 to 10,000)."},
        {"Column": "Product ID", "Role": "Identifier (Excluded from model)", "Meaning": "Quality prefix L/M/H followed by serial number."},
        {"Column": "Machine failure", "Role": "Primary Target (0 or 1)", "Meaning": "1 if the machine failed, 0 otherwise."},
        {"Column": "TWF", "Role": "Failure Mode Flag", "Meaning": "Tool Wear Failure — tool worn beyond operational limit."},
        {"Column": "HDF", "Role": "Failure Mode Flag", "Meaning": "Heat Dissipation Failure — small process/air temp gap + low speed."},
        {"Column": "PWF", "Role": "Failure Mode Flag", "Meaning": "Power Failure — torque × speed outside safe power band."},
        {"Column": "OSF", "Role": "Failure Mode Flag", "Meaning": "Overstrain Failure — tool wear × torque exceeds variant limit."},
        {"Column": "RNF", "Role": "Failure Mode Flag", "Meaning": "Random Failure — rare failure not tied to deterministic thresholds."},
    ]
    output_rows = [
        {"Output Column": "Failure Risk (%)", "Source": "Random Forest Classifier", "Meaning": "Estimated probability (0–100%) that operating conditions match failure patterns."},
        {"Output Column": "Risk Level", "Source": "Risk Engine", "Meaning": "Low (<20%), Moderate (20–49%), High (50–74%), Critical (≥75%)."},
        {"Output Column": "Anomaly Score (0–1)", "Source": "Isolation Forest", "Meaning": "How unusual the parameter combination is (0 = typical, 1 = highly unusual)."},
        {"Output Column": "Health Status", "Source": "Risk Engine", "Meaning": "Combined status: Normal, Watch, Warning, or Critical."},
        {"Output Column": "Alert State", "Source": "History Database", "Meaning": "Workflow tracking: Open, Acknowledged, or Resolved."},
    ]

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**2. Dataset Identifiers, Target & Failure Modes**")
        st.dataframe(pd.DataFrame(dataset_only_rows), use_container_width=True, hide_index=True)
    with g2:
        st.markdown("**3. Application Output Columns**")
        st.dataframe(pd.DataFrame(output_rows), use_container_width=True, hide_index=True)

    st.divider()
    render_section_title("Dataset & model summary", "Validated AI4I 2020 dataset statistics and Random Forest evaluation metrics.")
    if dataset_summary is not None and dataset_frame is not None:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Dataset Rows", f"{dataset_summary.rows:,}", "Validated AI4I records")
        with m2:
            render_metric_card("Failure Rate", f"{dataset_summary.failure_rate:.2%}", f"{dataset_summary.failure_count_yes} recorded failures")
        with m3:
            render_metric_card("Missing Cells", str(dataset_summary.missing_cells), "Across 14 columns")
        with m4:
            render_metric_card("Duplicates Removed", str(dataset_summary.duplicate_rows_removed), "Exact duplicate rows")

        with st.expander("Preview first 8 rows of raw dataset (ai4i2020.csv)", expanded=False):
            st.dataframe(dataset_frame.head(8), use_container_width=True, hide_index=True)
    else:
        render_empty_state("Dataset unavailable", dataset_error or "Place ai4i2020.csv into data/raw/.")

    metrics = artifacts.get("metrics")
    if metrics:
        st.write("")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        with mc1:
            render_metric_card("Precision", f"{metrics['precision']:.1%}", "Failure class")
        with mc2:
            render_metric_card("Recall", f"{metrics['recall']:.1%}", "Failure class")
        with mc3:
            render_metric_card("F1 Score", f"{metrics['f1_score']:.3f}", "Holdout test")
        with mc4:
            render_metric_card("ROC-AUC", f"{metrics['roc_auc']:.4f}", "Discrimination")
        with mc5:
            render_metric_card("PR-AUC", f"{metrics['pr_auc']:.4f}", "Precision-Recall AUC")

        if config.CONFUSION_MATRIX_PATH.exists():
            with st.expander("View holdout confusion matrix", expanded=False):
                st.image(str(config.CONFUSION_MATRIX_PATH), caption="Random Forest Confusion Matrix (20% holdout)")

    st.divider()
    render_section_title("History analytics", "Summary charts from saved prediction history.")
    engine = AnalyticsEngine(str(config.DATABASE_PATH))
    summary = engine.get_summary()
    if summary["total_assessments"] == 0:
        render_empty_state(
            "No history analytics yet",
            "Save one or more machine checks to generate interactive charts and a downloadable report.",
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            hc = summary["assessments_by_health"]
            st.plotly_chart(
                px.bar(x=list(hc.keys()), y=list(hc.values()), labels={"x": "Health Status", "y": "Count"}, title="Checks by Health Status"),
                use_container_width=True,
            )
        with c2:
            rc = summary["assessments_by_risk"]
            st.plotly_chart(
                px.pie(names=list(rc.keys()), values=list(rc.values()), title="Checks by Risk Level"),
                use_container_width=True,
            )
        st.download_button(
            "Download Analytics Text Report (.txt)",
            data=generate_text_report(str(config.DATABASE_PATH)),
            file_name="machine_health_analytics_report.txt",
            mime="text/plain",
        )

    with st.expander("System & environment diagnostics", expanded=False):
        ecols = st.columns(3)
        for col, chk in zip(ecols, env_checks):
            with col:
                render_status_card(chk.title, chk.status, chk.detail, chk.tone)
        st.caption(f"History database records: {db_count}")
        pkg_df = pd.DataFrame(
            [{"Package": p.name, "Required >=": p.minimum, "Installed": p.installed or "Missing", "Status": "OK" if p.ok else "Update"} for p in packages]
        )
        st.dataframe(pkg_df, use_container_width=True, hide_index=True)


def main() -> None:
    inject_global_styles()

    packages = _package_statuses()
    env_checks = (_check_python(), _check_libraries(packages), _check_folders())
    foundation_tone = (
        "error"
        if any(c.tone == "error" for c in env_checks)
        else ("watch" if any(c.tone == "watch" for c in env_checks) else "ready")
    )

    dataset_frame, dataset_summary, dataset_error = _load_validated_dataset()
    artifacts = _load_ml_artifacts()
    db = _init_database()
    try:
        db_count = sum(db.count_by_status().values())

        LOGGER.info(
            "Startup checks complete: foundation=%s dataset=%s models_ready=%s history_count=%s",
            foundation_tone,
            "loaded" if dataset_summary else "missing",
            artifacts.get("ready", False),
            db_count,
        )

        page = _render_sidebar(foundation_tone, dataset_summary, artifacts, db_count)

        render_page_header(
            "Machine health, with clear next steps",
            (
                "Simple predictive maintenance workspace: check a single machine, score a CSV batch, "
                "track alerts, and inspect every input feature and output column."
            ),
            eyebrow="AI4I 2020 · Machine health decision support",
            status_label="Ready" if foundation_tone == "ready" and artifacts.get("ready") else "Review Status",
            status_tone=foundation_tone if artifacts.get("ready") else "watch",
        )

        if page == "1. Check a Machine":
            _render_single_check_page(artifacts, db)
        elif page == "2. Batch CSV Check":
            _render_batch_page(artifacts, dataset_frame, db)
        elif page == "3. History & Alerts":
            _render_history_page(db)
        else:
            _render_reference_page(
                env_checks,
                packages,
                dataset_frame,
                dataset_summary,
                dataset_error,
                artifacts,
                db_count,
            )

        render_footer(
            "Decision support only. Machine Health Monitor does not guarantee failures, "
            "predict an exact failure date, or calculate remaining useful life. "
            "Verify results with qualified maintenance personnel."
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
