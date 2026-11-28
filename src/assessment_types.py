"""Shared data types for assessment, risk, and recommendation modules.

Kept in a separate module to avoid circular imports between the risk engine
and the recommendation engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RangeWarning:
    field: str
    value: float
    min: float
    max: float
    direction: str  # "low" or "high"


@dataclass(frozen=True)
class AssessmentInputs:
    failure_risk: float
    risk_level: str
    anomaly_label: str
    anomaly_score: float
    is_anomaly: bool
    failure_category: str
    failure_category_code: str | None
    input_values: dict[str, float]
    input_ranges: dict[str, dict[str, float]]
    product_type: str | None = None
    target: int | None = None


@dataclass(frozen=True)
class AssessmentResult:
    failure_risk: float
    risk_level: str
    health_status: str
    health_status_label: str
    anomaly_label: str
    anomaly_score: float
    is_anomaly: bool
    failure_category: str
    failure_category_code: str | None
    range_warnings: tuple[RangeWarning, ...] = field(default_factory=tuple)
    recommendations: tuple[str, ...] = field(default_factory=tuple)
    explanation: str = ""
    is_decision_support: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["range_warnings"] = [
            {
                "field": w.field,
                "value": w.value,
                "min": w.min,
                "max": w.max,
                "direction": w.direction,
            }
            for w in self.range_warnings
        ]
        data["recommendations"] = list(self.recommendations)
        return data
