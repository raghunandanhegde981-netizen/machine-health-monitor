"""Recommendation engine tests."""

from __future__ import annotations

from src.assessment_types import AssessmentInputs
from src.recommendations import generate_recommendations
from src.risk_engine import (
    ANOMALY_SEVERE_MIN,
    ANOMALY_UNUSUAL_MIN,
    risk_level_from_score,
)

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
    is_anomaly: bool = False,
    input_values: dict[str, float] | None = None,
) -> AssessmentInputs:
    if anomaly_label is None:
        if anomaly_score >= ANOMALY_SEVERE_MIN:
            anomaly_label = "Severe abnormality detected"
        elif anomaly_score >= ANOMALY_UNUSUAL_MIN:
            anomaly_label = "Unusual operating condition detected"
        else:
            anomaly_label = "No significant anomaly detected"
    if is_anomaly is False and anomaly_score >= ANOMALY_UNUSUAL_MIN:
        is_anomaly = True
    return AssessmentInputs(
        failure_risk=failure_risk,
        risk_level=risk_level_from_score(failure_risk),
        anomaly_label=anomaly_label,
        anomaly_score=anomaly_score,
        is_anomaly=is_anomaly,
        failure_category="No failure",
        failure_category_code=None,
        input_values=input_values if input_values is not None else dict(INPUT_VALUES),
        input_ranges=dict(INPUT_RANGES),
    )


def test_normal_receives_empty_recommendations() -> None:
    result = generate_recommendations(
        _inputs(failure_risk=0.05, anomaly_score=0.10),
        (),
        "Normal",
    )
    assert result == ()


def test_watch_receives_empty_recommendations() -> None:
    result = generate_recommendations(
        _inputs(failure_risk=0.30, anomaly_score=0.10),
        (),
        "Watch",
    )
    assert result == ()


def test_high_tool_wear_recommendation() -> None:
    values = dict(INPUT_VALUES)
    values["Tool wear [min]"] = 220.0
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = generate_recommendations(inputs, (), "Warning")
    assert any("cutting tool" in rec for rec in result)


def test_high_temperature_recommendation() -> None:
    values = dict(INPUT_VALUES)
    values["Process temperature [K]"] = 313.0
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = generate_recommendations(inputs, (), "Warning")
    assert any("cooling" in rec.lower() for rec in result)


def test_high_torque_recommendation() -> None:
    values = dict(INPUT_VALUES)
    values["Torque [Nm]"] = 70.0
    inputs = _inputs(failure_risk=0.60, input_values=values)
    result = generate_recommendations(inputs, (), "Warning")
    assert any("mechanical load" in rec for rec in result)


def test_high_failure_risk_recommendation() -> None:
    inputs = _inputs(failure_risk=0.80, anomaly_score=0.10)
    result = generate_recommendations(inputs, (), "Critical")
    assert any("maintenance inspection" in rec for rec in result)


def test_high_anomaly_recommendation() -> None:
    inputs = _inputs(
        failure_risk=0.10,
        anomaly_score=0.50,
        anomaly_label="Unusual operating condition detected",
        is_anomaly=True,
    )
    result = generate_recommendations(inputs, (), "Watch")
    assert any("sensor" in rec.lower() for rec in result)


def test_high_speed_overstrain_recommendation() -> None:
    values = dict(INPUT_VALUES)
    values["Rotational speed [rpm]"] = 2800.0
    inputs = _inputs(failure_risk=0.10, input_values=values)
    result = generate_recommendations(inputs, (), "Watch")
    assert any("stress points" in rec for rec in result)


def test_warning_receives_planned_work_order() -> None:
    inputs = _inputs(failure_risk=0.60, anomaly_score=0.10)
    result = generate_recommendations(inputs, (), "Warning")
    assert any("planned maintenance work order" in rec for rec in result)


def test_critical_receives_planned_work_order() -> None:
    inputs = _inputs(failure_risk=0.80, anomaly_score=0.10)
    result = generate_recommendations(inputs, (), "Critical")
    assert any("planned maintenance work order" in rec for rec in result)


def test_recommendations_are_deduplicated() -> None:
    values = dict(INPUT_VALUES)
    values["Tool wear [min]"] = 220.0
    values["Torque [Nm]"] = 70.0
    inputs = _inputs(failure_risk=0.80, input_values=values)
    result = generate_recommendations(inputs, (), "Critical")
    # No duplicate recommendations
    assert len(result) == len(set(result))


def test_recommendations_are_rule_based_not_commands() -> None:
    # Recommendations should be suggestions, not commands
    inputs = _inputs(failure_risk=0.80, anomaly_score=0.10)
    result = generate_recommendations(inputs, (), "Critical")
    for rec in result:
        assert "must" not in rec.lower()
        assert "shall" not in rec.lower()
        assert "will" not in rec.lower()
