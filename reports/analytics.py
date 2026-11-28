"""Analytics and reporting module for Phase 9.

Provides dashboards, visualizations, and analytics based on
the prediction history database and model performance data.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


class AnalyticsEngine:
    """Analytics engine for prediction history and model performance."""

    def __init__(self, db_path: str = "data/prediction_history.db") -> None:
        self.db_path = db_path
        self._df: Optional[pd.DataFrame] = None

    @property
    def df(self) -> pd.DataFrame:
        """Load and cache the database as a pandas DataFrame."""
        if self._df is None:
            self._df = self._load_data()
        return self._df

    def _load_data(self) -> pd.DataFrame:
        """Load prediction history from SQLite database."""
        conn = sqlite3.connect(self.db_path)
        try:
            df = pd.read_sql_query(
                """
                SELECT created_at, machine_id, product_type,
                       air_temperature, process_temperature,
                       rotational_speed, torque, tool_wear,
                       failure_risk, risk_level, health_status,
                       anomaly_status, anomaly_score, failure_category,
                       recommendation, alert_state
                FROM prediction_history
                """,
                conn,
            )
            # Ensure proper types
            df["created_at"] = pd.to_datetime(df["created_at"])
            df["failure_risk"] = df["failure_risk"].astype(float)
            df["anomaly_score"] = df["anomaly_score"].astype(float)
            return df
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        """Get overall summary statistics."""
        if self.df.empty:
            return self._empty_summary()

        return {
            "total_assessments": len(self.df),
            "date_range": {
                "start": self.df["created_at"].min().strftime("%Y-%m-%d"),
                "end": self.df["created_at"].max().strftime("%Y-%m-%d"),
            },
            "assessments_by_health": self.df["health_status"].value_counts().to_dict(),
            "assessments_by_risk": self.df["risk_level"].value_counts().to_dict(),
            "assessments_by_alert": self.df["alert_state"].value_counts().to_dict(),
            "average_failure_risk": float(self.df["failure_risk"].mean()),
            "average_anomaly_score": float(self.df["anomaly_score"].mean()),
        }

    def _empty_summary(self) -> Dict[str, Any]:
        return {
            "total_assessments": 0,
            "date_range": {"start": None, "end": None},
            "assessments_by_health": {},
            "assessments_by_risk": {},
            "assessments_by_alert": {},
            "average_failure_risk": 0.0,
            "average_anomaly_score": 0.0,
        }

    # ------------------------------------------------------------------
    # Time-based analytics
    # ------------------------------------------------------------------

    def get_daily_counts(self, days: int = 30) -> pd.DataFrame:
        """Get assessment counts per day for the last N days."""
        if self.df.empty:
            return pd.DataFrame(columns=["date", "count"])

        cutoff = datetime.now() - timedelta(days=days)
        recent = self.df[self.df["created_at"] >= cutoff]
        daily = recent.groupby(recent["created_at"].dt.date).size().reset_index(name="count")
        daily["date"] = pd.to_datetime(daily["date"])
        return daily

    def get_health_transitions(self) -> pd.DataFrame:
        """Get health status transitions over time."""
        if self.df.empty:
            return pd.DataFrame(columns=["date", "health_status", "count"])

        daily = (
            self.df.groupby([self.df["created_at"].dt.date, "health_status"])
            .size()
            .reset_index(name="count")
        )
        daily["date"] = pd.to_datetime(daily["date"])
        return daily

    # ------------------------------------------------------------------
    # Risk distribution analytics
    # ------------------------------------------------------------------

    def get_risk_distribution(self) -> Dict[str, Any]:
        """Get failure risk distribution analytics."""
        if self.df.empty:
            return {"ranges": {}, "by_level": {}}

        bins = [0, 0.2, 0.5, 0.75, 1.0]
        labels = ["Low (<0.2)", "Moderate (0.2-0.5)", "High (0.5-0.75)", "Critical (>=0.75)"]
        df_copy = self.df.copy()
        df_copy["risk_bin"] = pd.cut(df_copy["failure_risk"], bins=bins, labels=labels, include_lowest=True)

        by_level = df_copy["risk_bin"].value_counts().to_dict()
        ranges = {}
        for label in labels:
            count = df_copy[df_copy["risk_bin"] == label].shape[0]
            ranges[label] = {
                "count": int(count),
                "percentage": float(count / len(df_copy) * 100) if len(df_copy) > 0 else 0.0,
            }

        return {"ranges": ranges, "by_level": by_level}

    # ------------------------------------------------------------------
    # Anomaly analytics
    # ------------------------------------------------------------------

    def get_anomaly_distribution(self) -> Dict[str, Any]:
        """Get anomaly detection distribution analytics."""
        if self.df.empty:
            return {"by_status": {}, "by_severity": {}}

        by_status = self.df["anomaly_status"].value_counts().to_dict()

        severity_map = {
            "No significant anomaly detected": "normal",
            "Unusual operating condition detected": "unusual",
            "Severe abnormality detected": "severe",
        }
        df_copy = self.df.copy()
        df_copy["severity"] = df_copy["anomaly_status"].map(severity_map)
        by_severity = df_copy["severity"].value_counts().to_dict()

        return {"by_status": by_status, "by_severity": by_severity}

    # ------------------------------------------------------------------
    # Visualization methods
    # ------------------------------------------------------------------

    def plot_risk_distribution(self) -> go.Figure:
        """Plot risk level distribution donut chart."""
        summary = self.get_summary()
        risk_levels = ["Low", "Moderate", "High", "Critical"]
        counts = [summary["assessments_by_risk"].get(k, 0) for k in risk_levels]

        fig = go.Figure(data=[go.Pie(
            labels=risk_levels,
            values=counts,
            hole=0.6,
            title="Failure Risk Distribution",
            textinfo="percent+label",
        )])

        fig.update_traces(
            hovertemplate="<b>%{label}</b>: %{value} assessments<extra></extra>"
        )
        fig.update_layout(
            title_x=0.5,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        return fig

    def plot_daily_assessments(self, days: int = 30) -> go.Figure:
        """Plot daily assessment counts line chart."""
        daily = self.get_daily_counts(days)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily["date"],
            y=daily["count"],
            mode="lines+markers",
            name="Assessments",
            line=dict(color="royalblue", width=2),
        ))

        fig.update_traces(
            hovertemplate="<b>%{x|%Y-%m-%d}</b>: %{y} assessments<extra></extra>"
        )

        fig.update_layout(
            title=f"Daily Assessments (last {days} days)",
            xaxis_title="Date",
            yaxis_title="Number of Assessments",
            title_x=0.5,
            margin=dict(l=20, r=20, t=40, b=20),
            height=400,
        )
        return fig

    def plot_anomaly_severity(self) -> go.Figure:
        """Plot anomaly severity donut chart."""
        anomaly = self.get_anomaly_distribution()
        severity_labels = ["Normal", "Unusual", "Severe"]
        counts = [
            anomaly["by_status"].get("No significant anomaly detected", 0),
            anomaly["by_status"].get("Unusual operating condition detected", 0),
            anomaly["by_status"].get("Severe abnormality detected", 0),
        ]

        fig = go.Figure(data=[go.Pie(
            labels=severity_labels,
            values=counts,
            hole=0.5,
            title="Anomaly Severity Distribution",
            textinfo="percent+label",
        )])

        fig.update_traces(
            hovertemplate="<b>%{label}</b>: %{value} assessments<extra></extra>"
        )
        fig.update_layout(
            title_x=0.5,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        return fig

    def plot_failure_risk_histogram(self) -> go.Figure:
        """Plot failure risk histogram."""
        if self.df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No assessment data yet",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
            )
            return fig

        fig = go.Figure(go.Histogram(
            x=self.df["failure_risk"],
            nbinsx=20,
            marker_color="royalblue",
            opacity=0.7,
        ))

        fig.update_traces(
            hovertemplate="<b>Risk:</b> %{x:.3f}<br><b>Count:</b> %{y}<extra></extra>"
        )

        fig.update_layout(
            title="Failure Risk Distribution",
            xaxis_title="Failure Risk",
            yaxis_title="Count",
            title_x=0.5,
            margin=dict(l=20, r=20, t=40, b=20),
            height=400,
        )
        return fig

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_text_report(self) -> str:
        """Generate a text summary report of the analytics."""
        summary = self.get_summary()
        risk_dist = self.get_risk_distribution()
        anomaly = self.get_anomaly_distribution()

        lines = [
            "=" * 60,
            "PHASE 9: Analytics & Reporting Report",
            "=" * 60,
            "",
            "OVERALL SUMMARY",
            "-" * 40,
            f"Total Assessments:  {summary['total_assessments']}",
            f"Date Range:        {summary['date_range']['start']} "
            f"to {summary['date_range']['end']}",
            f"Average Failure Risk: {summary['average_failure_risk']:.1%}",
            f"Average Anomaly Score: {summary['average_anomaly_score']:.3f}",
            "",
            "HEALTH STATUS DISTRIBUTION",
            "-" * 40,
        ]
        for status, count in summary["assessments_by_health"].items():
            label = {"Normal": "🟢", "Watch": "🟡", "Warning": "🟠", "Critical": "🔴"}.get(status, "⚪")
            lines.append(f"  {label} {status}: {count}")

        lines.extend(["", "RISK LEVEL DISTRIBUTION", "-" * 40])
        for level, count in summary["assessments_by_risk"].items():
            lines.append(f"  {level}: {count}")

        lines.extend(["", "ALERT STATE DISTRIBUTION", "-" * 40])
        for state, count in summary["assessments_by_alert"].items():
            lines.append(f"  {state}: {count}")

        lines.extend(["", "RISK DISTRIBUTION", "-" * 40])
        for range_label, data in risk_dist["ranges"].items():
            lines.append(f"  {range_label}: {data['count']} ({data['percentage']:.1f}%)")

        lines.extend(["", "ANOMALY DISTRIBUTION", "-" * 40])
        for status, count in anomaly["by_status"].items():
            lines.append(f"  {status}: {count}")
        for severity, count in anomaly["by_severity"].items():
            lines.append(f"  {severity}: {count}")

        lines.extend(["", "=" * 60])
        return "\n".join(lines)


# Singleton instance for easy import
_analytics_engine: Optional[AnalyticsEngine] = None


def get_analytics_engine(db_path: str = "data/prediction_history.db") -> AnalyticsEngine:
    """Get or create the analytics engine instance."""
    global _analytics_engine
    if _analytics_engine is None or _analytics_engine.db_path != db_path:
        _analytics_engine = AnalyticsEngine(db_path)
    return _analytics_engine


# Convenience functions
def get_summary(db_path: str = "data/prediction_history.db") -> Dict[str, Any]:
    """Get summary statistics from the prediction history database."""
    return get_analytics_engine(db_path).get_summary()


def get_daily_counts(days: int = 30, db_path: str = "data/prediction_history.db") -> pd.DataFrame:
    """Get daily assessment counts."""
    return get_analytics_engine(db_path).get_daily_counts(days)


def generate_text_report(db_path: str = "data/prediction_history.db") -> str:
    """Generate a text report from the prediction history."""
    return get_analytics_engine(db_path).generate_text_report()