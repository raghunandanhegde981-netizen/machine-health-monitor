"""Configurable risk engine and health-status logic.

Centralizes all risk thresholds and status rules in one module. The thresholds
and labels below are application defaults chosen for this product. They are NOT
universal industrial standards and should be tuned to the local operating
context.

Baseline status logic:
- Normal: low risk AND no significant anomaly
- Watch: moderate risk OR unusual operating condition
- Warning: high risk OR repeated abnormal indicators
- Critical: critical risk OR severe anomaly

Every valid assessment receives a health status. Every Warning or Critical
result receives a recommendation. Normal records do not receive unnecessary
alarming recommendations.
"""

from __future__ import annotations

from src.assessment_types import AssessmentInputs, AssessmentResult, RangeWarning
from src.recommendations import generate_recommendations

# ---------------------------------------------------------------------------
# Application thresholds (configurable, not industrial standards)
# ---------------------------------------------------------------------------
# Failure-risk bands as fractions of the model-estimated risk score (0 to 1).
# Low: < 0.20, Moderate: 0.20-<0.50, High: 0.50-<0.75, Critical: >= 0.75.
RISK_MODERATE_MIN = 0.20
RISK_HIGH_MIN = 0.50
RISK_CRITICAL_MIN = 0.75

# Anomaly score bands (0 = normal, higher = more abnormal).
ANOMALY_UNUSUAL_MIN = 0.40
ANOMALY_SEVERE_MIN = 0.70


def risk_level_from_score(failure_risk: float) -> str:
    """Map a model-estimated failure risk (0-1) to a risk level.

    Labels are configurable application defaults, not universal standards.
    """
    if failure_risk >= RISK_CRITICAL_MIN:
        return "Critical"
    if failure_risk >= RISK_HIGH_MIN:
        return "High"
    if failure_risk >= RISK_MODERATE_MIN:
        return "Moderate"
    return "Low"


def anomaly_severity_from_score(anomaly_score: float) -> str:
    """Map a normalized anomaly score (0-1) to a severity band.

    The score is an abnormality indicator, not a failure probability.
    """
    if anomaly_score >= ANOMALY_SEVERE_MIN:
        return "severe"
    if anomaly_score >= ANOMALY_UNUSUAL_MIN:
        return "unusual"
    return "normal"


def _describe_range_issues(
    input_values: dict[str, float],
    input_ranges: dict[str, dict[str, float]],
) -> tuple[tuple[RangeWarning, ...], str]:
    """Identify values outside training ranges and build a plain-English note."""
    warnings: list[RangeWarning] = []
    details: list[str] = []
    for field, rng in input_ranges.items():
        value = input_values.get(field)
        if value is None:
            continue
        if value < rng["min"]:
            warnings.append(
                RangeWarning(
                    field=field,
                    value=float(value),
                    min=float(rng["min"]),
                    max=float(rng["max"]),
                    direction="low",
                )
            )
            details.append(
                f"{field} is {value:g}, below the training minimum of {rng['min']:g}"
            )
        elif value > rng["max"]:
            warnings.append(
                RangeWarning(
                    field=field,
                    value=float(value),
                    min=float(rng["min"]),
                    max=float(rng["max"]),
                    direction="high",
                )
            )
            details.append(
                f"{field} is {value:g}, above the training maximum of {rng['max']:g}"
            )
    if details:
        note = "Input-range warning: " + "; ".join(details) + "."
    else:
        note = "All entered values are within the training-data ranges."
    return tuple(warnings), note


def _failure_category_factors(failure_category: str, category_code: str | None) -> str:
    if failure_category == "No failure":
        return "No failure mode is recorded for this assessment."
    if category_code:
        return f"The recorded failure category is {failure_category} ({category_code})."
    return f"The failure category is {failure_category}."


def _main_factors(
    inputs: AssessmentInputs,
    range_warnings: tuple[RangeWarning, ...],
    failure_category: str,
    category_code: str | None,
) -> list[str]:
    """Identify the main model-associated factors for plain-English explanation."""
    factors: list[str] = []
    values = inputs.input_values
    ranges = inputs.input_ranges

    tool_wear = values.get("Tool wear [min]")
    tw_max = ranges.get("Tool wear [min]", {}).get("max")
    if tool_wear is not None and tw_max is not None and tool_wear > tw_max * 0.8:
        factors.append("tool wear is high relative to the training range")

    torque = values.get("Torque [Nm]")
    tq_max = ranges.get("Torque [Nm]", {}).get("max")
    if torque is not None and tq_max is not None and torque > tq_max * 0.8:
        factors.append("torque is high relative to the training range")

    air_temp = values.get("Air temperature [K]")
    proc_temp = values.get("Process temperature [K]")
    if air_temp is not None and proc_temp is not None:
        if proc_temp - air_temp > 12.0:
            factors.append(
                "the process-to-air temperature gap is wider than typical"
            )

    speed = values.get("Rotational speed [rpm]")
    sp_max = ranges.get("Rotational speed [rpm]", {}).get("max")
    if speed is not None and sp_max is not None and speed > sp_max * 0.9:
        factors.append("rotational speed is near the top of the training range")

    if range_warnings:
        high = [w.field for w in range_warnings if w.direction == "high"]
        low = [w.field for w in range_warnings if w.direction == "low"]
        if high:
            factors.append(
                f"high out-of-range values for {', '.join(high)}"
            )
        if low:
            factors.append(
                f"low out-of-range values for {', '.join(low)}"
            )

    category_note = _failure_category_factors(failure_category, category_code)
    if category_code:
        factors.append(category_note)

    return factors


def build_explanation(
    inputs: AssessmentInputs,
    range_warnings: tuple[RangeWarning, ...],
    recommendations: tuple[str, ...],
) -> str:
    """Build a plain-English explanation of the assessment."""
    factors = _main_factors(
        inputs, range_warnings, inputs.failure_category, inputs.failure_category_code
    )
    range_note = ""
    if range_warnings:
        range_note = (
            " "
            + "; ".join(
                f"{w.field} is {w.value:g} ({w.direction} of range)"
                for w in range_warnings
            )
            + "."
        )

    risk_phrase = {
        "Critical": "a critical estimated failure risk",
        "High": "a high estimated failure risk",
        "Moderate": "a moderate estimated failure risk",
        "Low": "a low estimated failure risk",
    }[inputs.risk_level]

    anomaly_phrase = {
        "No significant anomaly detected": "and no significant anomaly",
        "Unusual operating condition detected": "with an unusual operating condition",
        "Severe abnormality detected": "with a severe abnormality",
    }.get(inputs.anomaly_label, "")

    factor_text = ""
    if factors:
        if len(factors) > 1:
            factor_text = (
                " Risk is elevated primarily because "
                + ", ".join(factors[:-1])
                + f" and {factors[-1]}"
                + "."
            )
        else:
            factor_text = f" Risk is elevated primarily because {factors[0]}."

    return (
        f"This machine shows {risk_phrase} ({inputs.failure_risk:.1%}) {anomaly_phrase}."
        + range_note
        + factor_text
        + " This is decision support, not a guarantee of failure."
    )


def assess_health(inputs: AssessmentInputs) -> AssessmentResult:
    """Determine health status, recommendations, and explanation for an assessment.

    Baseline status logic:
    - Normal: low risk AND no significant anomaly
    - Watch: moderate risk OR unusual operating condition
    - Warning: high risk OR repeated abnormal indicators
    - Critical: critical risk OR severe anomaly
    """
    range_warnings, _ = _describe_range_issues(
        inputs.input_values, inputs.input_ranges
    )
    has_range_warnings = len(range_warnings) > 0
    anomaly_severe = inputs.anomaly_label == "Severe abnormality detected"
    anomaly_unusual = inputs.anomaly_label == "Unusual operating condition detected"

    if inputs.risk_level == "Critical" or anomaly_severe:
        health_status = "Critical"
    elif inputs.risk_level == "High" or (
        anomaly_unusual and has_range_warnings
    ):
        health_status = "Warning"
    elif inputs.risk_level == "Moderate" or anomaly_unusual or has_range_warnings:
        health_status = "Watch"
    else:
        health_status = "Normal"

    recommendations = generate_recommendations(inputs, range_warnings, health_status)
    explanation = build_explanation(inputs, range_warnings, recommendations)

    return AssessmentResult(
        failure_risk=inputs.failure_risk,
        risk_level=inputs.risk_level,
        health_status=health_status,
        health_status_label=health_status,
        anomaly_label=inputs.anomaly_label,
        anomaly_score=inputs.anomaly_score,
        is_anomaly=inputs.is_anomaly,
        failure_category=inputs.failure_category,
        failure_category_code=inputs.failure_category_code,
        range_warnings=range_warnings,
        recommendations=recommendations,
        explanation=explanation,
    )
