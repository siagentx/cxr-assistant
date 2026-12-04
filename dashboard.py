"""Plotly-powered clinical insights dashboard for processed CXR Assist cases."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db import DEFAULT_DB_PATH, list_cases

STATUS_COLORS = {
    "approved": "#16a34a",
    "rejected": "#dc2626",
    "pending": "#d97706",
}


def render_dashboard(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Render the CXR Assist case analytics and review audit dashboard."""
    st.header("Case Analytics & Review Dashboard")
    cases = list_cases(limit=500, db_path=db_path)

    if not cases:
        st.info(
            "No cases have been processed yet. Upload or select a sample chest X-ray on the "
            "**Upload & Analyze** page to populate the dashboard."
        )
        return

    df = pd.DataFrame(cases)
    df["created_dt"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["status"] = df["status"].fillna("pending")

    total_cases = len(df)
    status_counts = Counter(df["status"].tolist())
    approved_count = status_counts.get("approved", 0)
    rejected_count = status_counts.get("rejected", 0)
    pending_count = status_counts.get("pending", 0)
    avg_confidence = float(df["top_probability"].mean()) if total_cases else 0.0
    needs_review_count = int((df["triage_status"] == "Needs doctor review").sum())

    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Cases", total_cases)
    col2.metric("Approved", approved_count)
    col3.metric("Rejected", rejected_count)
    col4.metric("Pending Review", pending_count)
    col5.metric("Avg Top Confidence", f"{avg_confidence * 100:.1f}%")

    st.caption(
        f"Triage summary: **{needs_review_count}** of **{total_cases}** cases flagged "
        f"`Needs doctor review`."
    )

    st.divider()

    # Row 1: Status Split + Finding Distribution
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Review Status Split")
        status_df = pd.DataFrame(
            [
                {"Status": s.capitalize(), "Key": s, "Count": status_counts.get(s, 0)}
                for s in ("approved", "rejected", "pending")
            ]
        )
        fig_status = px.pie(
            status_df,
            names="Status",
            values="Count",
            hole=0.48,
            color="Key",
            color_discrete_map=STATUS_COLORS,
        )
        fig_status.update_traces(textposition="inside", textinfo="value+percent")
        fig_status.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=340)
        st.plotly_chart(fig_status, width="stretch")

    with right_col:
        st.subheader("Top Finding Distribution")
        finding_counts = (
            df.groupby("top_finding", as_index=False)
            .agg(Cases=("id", "count"), Avg_Prob=("top_probability", "mean"))
            .sort_values("Cases", ascending=True)
        )
        fig_findings = px.bar(
            finding_counts,
            x="Cases",
            y="top_finding",
            orientation="h",
            text="Cases",
            hover_data={"Avg_Prob": ":.2f"},
            labels={"top_finding": "Top Predicted Finding", "Cases": "Case Count"},
            color="Avg_Prob",
            color_continuous_scale="Blues",
        )
        fig_findings.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            height=340,
            coloraxis_colorbar_title="Avg Prob",
        )
        st.plotly_chart(fig_findings, width="stretch")

    # Row 2: Cases Over Time + Confidence by Finding
    time_col, conf_col = st.columns(2)

    with time_col:
        st.subheader("Cases Processed Over Time")
        valid_time_df = df.dropna(subset=["created_dt"]).copy()
        if not valid_time_df.empty:
            unique_days = valid_time_df["created_dt"].dt.date.nunique()
            if unique_days <= 1:
                valid_time_df["bucket"] = valid_time_df["created_dt"].dt.strftime("%Y-%m-%d %H:00 UTC")
                bucket_label = "Hour (UTC)"
            else:
                valid_time_df["bucket"] = valid_time_df["created_dt"].dt.strftime("%Y-%m-%d")
                bucket_label = "Date (UTC)"

            time_counts = (
                valid_time_df.groupby(["bucket", "status"], as_index=False)
                .agg(Cases=("id", "count"))
                .sort_values("bucket")
            )
            fig_time = px.bar(
                time_counts,
                x="bucket",
                y="Cases",
                color="status",
                color_discrete_map=STATUS_COLORS,
                labels={"bucket": bucket_label, "status": "Status"},
            )
            fig_time.update_layout(
                barmode="stack",
                margin=dict(t=20, b=20, l=10, r=10),
                height=320,
            )
            st.plotly_chart(fig_time, width="stretch")
        else:
            st.info("Timestamps unavailable for time-series plotting.")

    with conf_col:
        st.subheader("Model Confidence Distribution")
        fig_conf = go.Figure()
        fig_conf.add_trace(
            go.Histogram(
                x=df["top_probability"],
                nbinsx=10,
                marker_color="#2563eb",
                name="Top Probability",
            )
        )
        fig_conf.add_vrect(
            x0=0.35,
            x1=0.65,
            fillcolor="#f59e0b",
            opacity=0.18,
            line_width=0,
            annotation_text="Uncertainty Zone (0.35–0.65)",
            annotation_position="top left",
        )
        fig_conf.update_layout(
            xaxis=dict(title="Top Finding Probability", range=[0, 1]),
            yaxis=dict(title="Case Count"),
            margin=dict(t=30, b=20, l=10, r=10),
            height=320,
        )
        st.plotly_chart(fig_conf, width="stretch")

    st.divider()
    st.subheader("Processed Case Log")

    filter_status = st.multiselect(
        "Filter by review status",
        options=["pending", "approved", "rejected"],
        default=["pending", "approved", "rejected"],
    )
    filtered = df[df["status"].isin(filter_status)] if filter_status else df.iloc[0:0]

    display_cols = [
        "id",
        "created_at",
        "filename",
        "top_finding",
        "top_probability",
        "triage_status",
        "status",
        "report_source",
        "reviewed_at",
    ]
    table_df = filtered[display_cols].copy()
    table_df["top_probability"] = table_df["top_probability"].map(lambda v: f"{v:.3f}")
    st.dataframe(table_df, width="stretch", hide_index=True)

    if not filtered.empty:
        selected_id = st.selectbox(
            "Inspect saved case report",
            options=filtered["id"].tolist(),
            format_func=lambda cid: f"Case #{cid}",
        )
        chosen = next((c for c in cases if c["id"] == selected_id), None)
        if chosen:
            with st.expander(
                f"Case #{chosen['id']} — {chosen['filename']} ({chosen['status'].upper()})",
                expanded=True,
            ):
                st.markdown(f"**Triage:** {chosen['triage_status']} — {chosen['triage_reason']}")
                if chosen["reviewer_notes"]:
                    st.markdown(f"**Reviewer Notes:** {chosen['reviewer_notes']}")
                st.markdown(chosen["final_report"])
