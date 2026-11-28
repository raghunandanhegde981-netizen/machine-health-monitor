"""Rule-based recommendation engine.

Recommendations are transparent, rule-based suggestions derived from assessment
inputs. They are NOT automatic maintenance commands. Normal records do not
receive unnecessary alarming recommendations.
"""

from __future__ import annotations

from src.assessment_types import AssessmentInputs, RangeWarning


def _relative_position(
    value: float | None,
    ranges: dict[str, dict[str, float]],
    field: str,
) -> float | None:
    """Return the value's relative position (0-1) within its training range."""
    if value is None:
        return None
    rng = ranges.get(field)
    if not rng:
        return None
    span = rng["max"] - rng["min"]
    if span <= 0:
        return None
    return (value - rng["min"]) / span


def generate_recommendations(
    inputs: AssessmentInputs,
    range_warnings: tuple[RangeWarning, ...],
    health_status: str,
) -> tuple[str, ...]:
    """Generate rule-based maintenance recommendations.

    These are clearly labelled suggestions, not automatic maintenance commands.
    Normal records return an empty tuple and receive no alarming recommendations.
    """
    if health_status == "Normal":
        return ()

    values = inputs.input_values
    ranges = inputs.input_ranges
    recs: list[str] = []

    tool_wear_pos = _relative_position(
        values.get("Tool wear [min]"), ranges, "Tool wear [min]"
    )
    if tool_wear_pos is not None and tool_wear_pos > 0.8:
        recs.append(
            "Inspect or replace the cutting tool and verify tool-life limits."
        )

    air_pos = _relative_position(
        values.get("Air temperature [K]"), ranges, "Air temperature [K]"
    )
    proc_pos = _relative_position(
        values.get("Process temperature [K]"), ranges, "Process temperature [K]"
    )
    if (air_pos is not None and air_pos > 0.9) or (
        proc_pos is not None and proc_pos > 0.9
    ):
        recs.append(
            "Inspect cooling, ventilation, thermal load, and temperature sensors."
        )

    torque_pos = _relative_position(
        values.get("Torque [Nm]"), ranges, "Torque [Nm]"
    )
    if torque_pos is not None and torque_pos > 0.8:
        recs.append(
            "Inspect mechanical load, material resistance, tool condition, and drive performance."
        )

    if inputs.risk_level in ("High", "Critical"):
        recs.append(
            "Schedule a maintenance inspection before continued high-load operation."
        )

    if inputs.is_anomaly and inputs.anomaly_label in (
        "Unusual operating condition detected",
        "Severe abnormality detected",
    ):
        recs.append(
            "Verify sensor readings and inspect the machine for unusual operating conditions."
        )

    speed_pos = _relative_position(
        values.get("Rotational speed [rpm]"), ranges, "Rotational speed [rpm]"
    )
    if speed_pos is not None and speed_pos > 0.9:
        recs.append(
            "Reduce operating load where safe and inspect mechanical stress points."
        )

    if health_status in ("Warning", "Critical"):
        recs.append(
            "Prioritize a planned maintenance work order."
        )

    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for rec in recs:
        if rec not in seen:
            seen.add(rec)
            unique.append(rec)

    if health_status in ("Warning", "Critical") and not unique:
        unique.append(
            "Schedule a maintenance inspection before continued high-load operation."
        )

    return tuple(unique)
