"""Risk engine and health-status logic tests.

Covers every valid status combination:
- Normal: low risk AND no significant anomaly
- Watch: moderate risk OR unusual operating condition
- Warning: high risk OR repeated abnormal indicators
- Critical: critical risk OR severe anomaly
"""

from __future__ import annotations

import pytest

from src.assessment_types import AssessmentInputs, RangeWarning
from src.risk_engine import (
    RISK_CRITICAL_MIN,
    RISK_HIGH_MIN,
    RISK_MODERATE_MIN,
    ANOMALY_SEVERE_MIN,
    ANOMALY_UNUSUAL_MIN,
    assess_health,
    anomaly_severity_from_score,
    build_explanation,
    risk_level_from_score,
)
from src.recommendations import generate_recommendations

INPUT_RANGES = {
    "Air temperature [K]": {"min": 295.3, "max": 304.5, "median": 300.1},
    "Process temperature [K]": {"min": 305.7, "max": 313.8, "median": 310.1},
    "Rotational speed [rpm]": {"min": 1168.0, "max": 2886.0, "median": 1503.0},
    "Torque [Nm]": {"min": 3.8, "max": 76.6, "median": 40.1},
    "Tool wear [min]": {"min": 0.0, "max": 253.0, "median": 108.0},
}

INPUT_VALUES = {
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100.0,
}


def _inputs(
    *,
    failure_risk: float = 0.05,
    anomaly_label: str | None = None,
    anomaly_score: float = 0.10,
    failure_category: str = "No failure",
    category_code: str | None = None,
    input_values: dict[str, float] | None = None,
) -> AssessmentInputs:
    if anomaly_label is None:
        if anomaly_score >= ANOMALY_SEVERE_MIN:
            anomaly_label = "Severe abnormality detected"
        elif anomaly_score >= ANOMALY_UNUSUAL_MIN:
            anomaly_label = "Unusual operating condition detected"
        else:
            anomaly_label = "No significant anomaly detected"
    return AssessmentInputs(
        failure_risk=failure_risk,
        risk_level=risk_level_from_score(failure_risk),
        anomaly_label=anomaly_label,
        anomaly_score=anomaly_score,
        is_anomaly=anomaly_score >= ANOMALY_UNUSUAL_MIN,
        failure_category=failure_category,
        failure_category_code=category_code,
        input_values=input_values if input_values is not None else dict(INPUT_VALUES),
        input_ranges=dict(INPUT_RANGES),
    )


def test_risk_thresholds_are_application_defaults() -> None:
    assert RISK_MODERATE_MIN == 0.20
    assert RISK_HIGH_MIN == 0.50
    assert RISK_CRITICAL_MIN == 0.75
    assert ANOMALY_UNUSUAL_MIN == 0.40
    assert ANOMALY_SEVERE_MIN == 0.70


def test_risk_level_from_score_bands() -> None:
    assert risk_level_from_score(0.10) == "Low"
    assert risk_level_from_score(0.20) == "Moderate"
    assert risk_level_from_score(0.49) == "Moderate"
    assert risk_level_from_score(0.50) == "High"
    assert risk_level_from_score(0.74) == "High"
    assert risk_level_from_score(0.75) == "Critical"
    assert risk_level_from_score(0.90) == "Critical"


def test_anomaly_severity_bands() -> None:
    assert anomaly_severity_from_score(0.10) == "normal"
    assert anomaly_severity_from_score(0.40) == "unusual"
    assert anomaly_severity_from_score(0.69) == "unusual"
    assert anomaly_severity_from_score(0.70) == "severe"
    assert anomaly_severity_from_score(0.99) == "severe"


def test_normal_status_low_risk_no_anomaly() -> None:
    result = assess_health(_inputs(failure_risk=0.05, anomaly_score=0.10))
    assert result.health_status == "Normal"
    assert result.recommendations == ()
    assert "low estimated failure risk" in result.explanation
    assert "no significant anomaly" in result.explanation


def test_normal_status_with_range_warning_becomes_watch() -> None:
    values = dict(INPUT_VALUES)
    values["Air temperature [K]"] = 305.0  # above max 304.5
    inputs = _inputs(
        failure_risk=0.05,
        anomaly_score=0.10,
        input_values=values,
    )
    result = assess_health(inputs)
    assert result.health_status == "Watch"
    assert len(result.range_warnings) == 1


def test_watch_status_moderate_risk() -> None:
    result = assess_health(_inputs(failure_risk=0.30, anomaly_score=0.10))
    assert result.health_status == "Watch"
    assert result.recommendations == ()


def test_watch_status_unusual_anomaly() -> None:
    result = assess_health(
        _inputs(failure_risk=0.05, anomaly_score=0.50)
    )
    assert result.health_status == "Watch"


def test_warning_status_high_risk() -> None:
    result = assess_health(_inputs(failure_risk=0.60, anomaly_score=0.10))
    assert result.health_status == "Warning"
    assert len(result.recommendations) > 0


def test_warning_status_repeated_abnormal_indicators() -> None:
    # Unusual anomaly + out-of-range input = repeated abnormal indicators
    values = dict(INPUT_VALUES)
    values["Torque [Nm]"] = 77.0  # above max 76.6
    inputs = _inputs(
        failure_risk=0.10,
        anomaly_score=0.50,
        input_values=values,
    )
    result = assess_health(inputs)
    assert result.health_status == "Warning"
    assert len(result.recommendations) > 0


def test_critical_status_critical_risk() -> None:
    result = assess_health(_inputs(failure_risk=0.80, anomaly_score=0.10))
    assert result.health_status == "Critical"
    assert len(result.recommendations) > 0


def test_critical_status_severe_anomaly() -> None:
    result = assess_health(
        _inputs(failure_risk=0.05, anomaly_score=0.85)
    )
    assert result.health_status == "Critical"
    assert len(result.recommendations) > 0


def test_every_status_receives_recommendation_when_warning_or_critical() -> None:
    for status, risk, anomaly in [
        ("Warning", 0.60, 0.10),
        ("Critical", 0.80, 0.10),
        ("Critical", 0.05, 0.85),
    ]:
        result = assess_health(_inputs(failure_risk=risk, anomaly_score=anomaly))
        assert result.health_status == status
        assert len(result.recommendations) > 0, f"{status} should have recommendations"


def test_normal_receives_no_recommendations() -> None:
    result = assess_health(_inputs(failure_risk=0.05, anomaly_score=0.10))
    assert result.health_status == "Normal"
    assert result.recommendations == ()


def test_watch_receives_no_unnecessary_alarming_recommendations() -> None:
    result = assess_health(_inputs(failure_risk=0.30, anomaly_score=0.10))
    assert result.health_status == "Watch"
    assert result.recommendations == ()


def test_recommendation_high_tool_wear() -> None:
    values = dict(INPUT_VALUES)
    values["Tool wear [min]"] = 220.0  # above 80% of max 253.0
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = assess_health(inputs)
    assert any("cutting tool" in rec for rec in result.recommendations)


def test_recommendation_high_temperature() -> None:
    values = dict(INPUT_VALUES)
    values["Process temperature [K]"] = 313.0  # near max 313.8
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = assess_health(inputs)
    assert any("cooling" in rec.lower() for rec in result.recommendations)


def test_recommendation_high_torque() -> None:
    values = dict(INPUT_VALUES)
    values["Torque [Nm]"] = 70.0  # above 80% of max 76.6
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = assess_health(inputs)
    assert any("mechanical load" in rec for rec in result.recommendations)


def test_recommendation_high_anomaly() -> None:
    result = assess_health(
        _inputs(failure_risk=0.10, anomaly_score=0.50)
    )
    assert any("sensor" in rec.lower() for rec in result.recommendations)


def test_recommendation_high_speed_overstrain() -> None:
    values = dict(INPUT_VALUES)
    values["Rotational speed [rpm]"] = 2800.0  # above 90% of max 2886.0
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = assess_health(inputs)
    assert any("stress points" in rec for rec in result.recommendations)


def test_explanation_includes_risk_and_anomaly() -> None:
    result = assess_health(_inputs(failure_risk=0.60, anomaly_score=0.50))
    assert "high estimated failure risk" in result.explanation
    assert "unusual operating condition" in result.explanation
    assert "decision support" in result.explanation
    assert "not a guarantee" in result.explanation


def test_explanation_includes_failure_category() -> None:
    result = assess_health(
        _inputs(
            failure_risk=0.60,
            anomaly_score=0.10,
            failure_category="Tool wear failure",
            category_code="TWF",
        )
    )
    assert "Tool wear failure" in result.explanation


def test_failure_category_handling_no_failure() -> None:
    result = assess_health(
        _inputs(
            failure_risk=0.05,
            anomaly_score=0.10,
            failure_category="No failure",
            category_code=None,
        )
    )
    assert result.failure_category == "No failure"
    assert result.failure_category_code is None
    assert result.health_status == "Normal"


def test_failure_category_unspecified() -> None:
    result = assess_health(
        _inputs(
            failure_risk=0.30,
            anomaly_score=0.10,
            failure_category="Unspecified failure",
            category_code=None,
        )
    )
    assert result.failure_category == "Unspecified failure"
    assert result.health_status == "Watch"


def test_result_to_dict_is_serializable() -> None:
    result = assess_health(_inputs(failure_risk=0.60, anomaly_score=0.10))
    d = result.to_dict()
    assert d["health_status"] == "Warning"
    assert d["risk_level"] == "High"
    assert isinstance(d["recommendations"], list)
    assert isinstance(d["range_warnings"], list)
