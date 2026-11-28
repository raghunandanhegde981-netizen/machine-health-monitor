"""Phase 9: Analytics and Reporting Dashboard.

Displays analytics and reports based on the prediction history database.
Builds on the SQLite database from Phase 7 and assessment data from Phase 8.

Features:
- Summary statistics dashboard
- Risk distribution charts
- Anomaly severity analysis
- Daily assessment trends
- Text report generation
"""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from reports.analytics import get_analytics_engine, generate_text_report


st.set_page_config(
    page_title="Phase 9: Analytics & Reporting",
    page_icon="📊",
    layout="wide",
)

st.sidebar.title("Navigation")
selected_report = st.sidebar.selectbox(
    "Select Report",
    [
        "Summary Overview",
        "Risk Distribution",
        "Anomaly Analysis",
        "Daily Trends",
        "Text Report",
    ],
)


def load_analytics_engine() -> object:
    """Load the analytics engine with database auto-initialization."""
    from src.database import Database

    # Ensure database exists
    db_path = "data/prediction_history.db"
    db = Database(db_path)
    db.initialize()
    db.close()

    return get_analytics_engine(db_path)


def main() -> None:
    st.title("📊 Phase 9: Analytics & Reporting")
    st.caption("Prediction history analytics and reporting dashboard")

    engine = load_analytics_engine()

    # ---- Summary Overview ----
    if selected_report == "Summary Overview":
        st.header("Summary Overview")
        summary = engine.get_summary()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Assessments", summary["total_assessments"])
        col2.metric("Average Failure Risk", f"{summary['average_failure_risk']:.1%}")
        col3.metric("Average Anomaly Score", f"{summary['average_anomaly_score']:.3f}")
        col4.metric("Date Range",
                    f"{summary['date_range']['start']} to {summary['date_range']['end']}")

        st.write("")
        st.subheader("Health Status Distribution")
        health_colors = {"Normal": "🟢", "Watch": "🟡", "Warning": "🟠", "Critical": "🔴"}
        for status, count in summary["assessments_by_health"].items():
            color = health_colors.get(status, "⚪")
            st.caption(f"{color} {status}: {count}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Risk Level Distribution")
            for level, count in summary["assessments_by_risk"].items():
                st.caption(f"{level}: {count}")

        with col2:
            st.subheader("Alert State Distribution")
            for state, count in summary["assessments_by_alert"].items():
                st.caption(f"{state}: {count}")

    # ---- Risk Distribution ----
    elif selected_report == "Risk Distribution":
        st.header("Risk Distribution")

        risk_dist = engine.get_risk_distribution()

        col1, col2 = st.columns(2)
        with col1:
            st.write("**Risk Level Tiers**")
            for tier, data in risk_dist["ranges"].items():
                st.progress(data["percentage"] / 100, text=f"{tier}: {data['count']} ({data['percentage']:.1f}%)")

        with col2:
            fig = px.pie(
                values=[data["count"] for data in risk_dist["ranges"].values()],
                labels=list(risk_dist["ranges"].keys()),
                title="Failure Risk Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)

    # ---- Anomaly Analysis ----
    elif selected_report == "Anomaly Analysis":
        st.header("Anomaly Analysis")

        anomaly = engine.get_anomaly_distribution()

        col1, col2 = st.columns(2)
        with col1:
            st.write("**By Anomaly Status**")
            for status, count in anomaly["by_status"].items():
                st.caption(f"• {status}: {count}")

        with col2:
            st.write("**By Severity**")
            severity_map = {
                "normal": "🟢 Normal",
                "unusual": "🟡 Unusual",
                "severe": "🔴 Severe",
            }
            for severity, count in anomaly["by_severity"].items():
                st.caption(f"{severity_map.get(severity, severity)}: {count}")

        fig = px.pie(
            values=[anomaly["by_status"].get("No significant anomaly detected", 0),
                    anomaly["by_status"].get("Unusual operating condition detected", 0),
                    anomaly["by_status"].get("Severe abnormality detected", 0)],
            labels=["No anomaly", "Unusual", "Severe"],
            title="Anomaly Severity Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- Daily Trends ----
    elif selected_report == "Daily Trends":
        st.header("Daily Assessment Trends")

        days = st.slider("Lookback period (days)", 7, 90, 30)
        daily = engine.get_daily_counts(days)

        if daily.empty:
            st.info("No assessment records available for the selected lookback period.")
        else:
            fig = px.line(
                daily, x="date", y="count",
                title=f"Daily Assessments (last {days} days)",
                labels={"date": "Date", "count": "Number of Assessments"},
                markers=True,
            )
            fig.update_traces(hovertemplate="<b>%{x|%Y-%m-%d}</b>: %{y} assessments<extra></extra>")
            st.plotly_chart(fig, use_container_width=True)

            st.caption(f"Data from {daily['date'].min().strftime('%Y-%m-%d')} to {daily['date'].max().strftime('%Y-%m-%d')}")

    # ---- Text Report ----
    elif selected_report == "Text Report":
        st.header("Text Report")

        if st.button("Generate Report", type="primary"):
            with st.spinner("Generating text report..."):
                report = generate_text_report()

            st.download_button(
                label="Download Report (.txt)",
                data=report,
                file_name="phase9_analytics_report.txt",
                mime="text/plain",
            )
            st.text_area("Report Preview", report, height=400)

    # ---- Footer ----
    st.sidebar.markdown("---")
    st.sidebar.caption("Phase 9 of 12 · Analytics & Reporting")
    st.sidebar.caption("Built on SQLite history from Phase 7")


if __name__ == "__main__":
    main()