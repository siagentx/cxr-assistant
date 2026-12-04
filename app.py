"""CXR Assist — Streamlit UI for chest X-ray analysis, agentic report drafting, and clinician review."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from dashboard import render_dashboard
from db import create_case, get_case, init_db, update_case_review
from pipeline.analyze import AnalysisResult, analyze_image
from pipeline.report import REPORT_DISCLAIMER, ReportResult, draft_report
from pipeline.triage import STATUS_NEEDS_REVIEW, TriageResult, evaluate_triage

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_images"
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg")

st.set_page_config(
    page_title="CXR Assist — Research Prototype",
    page_icon="🫁",
    layout="wide",
)


def render_safety_banner() -> None:
    """Render persistent regulatory/safety disclaimer on every page."""
    st.error(
        "⚠️ **Research prototype. Not for clinical use. Not a medical device.** "
        "Outputs are experimental AI research aids and must not be used for diagnosis or patient care.",
        icon="🩺",
    )


def _list_sample_images() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return sorted(
        p for p in SAMPLE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )


def _render_step_tracker(
    step1_state: str,
    step2_state: str,
    step3_state: str,
) -> None:
    """Render a 3-step visual tracker for Analyze -> Draft -> Triage."""
    icons = {
        "pending": "⏳",
        "running": "🔄",
        "done": "✅",
        "error": "❌",
    }
    labels = {
        "pending": "Pending",
        "running": "Running...",
        "done": "Completed",
        "error": "Failed",
    }
    steps = [
        ("1. Analyze", "DenseNet-121 pathology & quality scan", step1_state),
        ("2. Draft", "Gemini structured report drafting", step2_state),
        ("3. Triage", "Uncertainty & quality routing", step3_state),
    ]
    cols = st.columns(3)
    for col, (title, subtitle, state) in zip(cols, steps):
        with col:
            with st.container(border=True):
                st.markdown(f"**{icons.get(state, '⏳')} {title}**")
                st.caption(subtitle)
                st.markdown(f"Status: `{labels.get(state, state)}`")


def _render_findings_chart(analysis: AnalysisResult) -> None:
    top_df = pd.DataFrame(
        [
            {"Pathology": label, "Probability": prob}
            for label, prob in analysis.top_findings
        ]
    ).sort_values("Probability", ascending=True)

    fig = px.bar(
        top_df,
        x="Probability",
        y="Pathology",
        orientation="h",
        text=top_df["Probability"].map(lambda v: f"{v * 100:.1f}%"),
        range_x=[0, 1],
        color="Probability",
        color_continuous_scale=["#60a5fa", "#f59e0b", "#dc2626"],
    )
    fig.add_vline(x=0.35, line_dash="dash", line_color="#d97706")
    fig.add_vline(x=0.65, line_dash="dash", line_color="#d97706")
    fig.update_layout(
        margin=dict(t=15, b=15, l=10, r=10),
        height=320,
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig, width="stretch")


def _run_pipeline(image_bytes: bytes, filename: str, tracker_slot) -> None:
    """Execute the 3-step pipeline and persist the pending case to SQLite."""
    with tracker_slot.container():
        _render_step_tracker("running", "pending", "pending")
    analysis = analyze_image(image_bytes, top_k=8)

    with tracker_slot.container():
        _render_step_tracker("done", "running", "pending")
    report = draft_report(
        findings=analysis.findings,
        quality_summary=analysis.quality.summary,
        model_name=analysis.model_name,
    )

    with tracker_slot.container():
        _render_step_tracker("done", "done", "running")
    triage = evaluate_triage(
        findings=analysis.findings,
        quality_poor=analysis.quality.is_poor,
        quality_issues=analysis.quality.issues,
    )

    with tracker_slot.container():
        _render_step_tracker("done", "done", "done")

    case_id = create_case(
        filename=filename,
        top_finding=analysis.top_finding,
        top_probability=analysis.top_probability,
        findings=analysis.findings,
        quality=analysis.quality.to_dict(),
        triage_status=triage.status,
        triage_reason=triage.reason,
        report_source=report.source,
        draft_report=report.text,
    )

    st.session_state["active_result"] = {
        "case_id": case_id,
        "filename": filename,
        "image_bytes": image_bytes,
        "analysis": analysis,
        "report": report,
        "triage": triage,
    }
    st.session_state["draft_editor_text"] = report.text
    st.session_state["reviewer_notes_text"] = ""


def render_upload_page() -> None:
    """Render the chest X-ray upload, 3-step agent pipeline, and doctor review panel."""
    st.header("Chest X-Ray Analysis & Agentic Report Drafting")

    sample_files = _list_sample_images()
    source_tab, sample_tab = st.tabs(["Upload Chest X-Ray (PNG/JPG)", "Use Sample X-Ray"])

    selected_bytes: bytes | None = None
    selected_name: str | None = None

    with source_tab:
        uploaded = st.file_uploader(
            "Upload a frontal chest X-ray image (de-identified PNG or JPG only)",
            type=["png", "jpg", "jpeg"],
            help="Do not upload real patient data or images containing personal identifiers.",
        )
        if uploaded is not None:
            selected_bytes = uploaded.getvalue()
            selected_name = uploaded.name

    with sample_tab:
        if not sample_files:
            st.warning(
                "No files found in `sample_images/`. Run `python scripts/fetch_samples.py` "
                "or place PNG/JPG chest X-ray images into `sample_images/`."
            )
        else:
            sample_choice = st.selectbox(
                "Choose a public-dataset sample chest X-ray",
                options=sample_files,
                format_func=lambda p: p.name,
            )
            if sample_choice is not None:
                selected_bytes = sample_choice.read_bytes()
                selected_name = sample_choice.name

    if selected_bytes is not None and selected_name is not None:
        preview_col, action_col = st.columns([1, 2])
        with preview_col:
            try:
                st.image(selected_bytes, caption=f"Selected: {selected_name}", width="stretch")
            except Exception:
                st.warning("Preview unavailable; click Analyze to validate image.")

        with action_col:
            st.markdown(f"**Selected File:** `{selected_name}` ({len(selected_bytes) / 1024:.1f} KB)")
            st.caption(
                "Clicking **Run CXR Assist Pipeline** executes: "
                "1) Pretrained DenseNet-121 scoring, 2) Gemini report drafting, and 3) Triage routing."
            )
            run_clicked = st.button("🚀 Run CXR Assist Pipeline", type="primary")
    else:
        run_clicked = False

    st.subheader("Agent Pipeline Tracker")
    tracker_slot = st.empty()

    active = st.session_state.get("active_result")
    if run_clicked and selected_bytes is not None and selected_name is not None:
        try:
            _run_pipeline(selected_bytes, selected_name, tracker_slot)
            active = st.session_state.get("active_result")
        except ValueError as val_err:
            with tracker_slot.container():
                _render_step_tracker("error", "pending", "pending")
            st.error(f"Input image error: {val_err}")
            return
        except Exception as exc:  # noqa: BLE001
            with tracker_slot.container():
                _render_step_tracker("error", "pending", "pending")
            st.error(f"Unexpected pipeline error: {exc}")
            return
    elif active is not None:
        with tracker_slot.container():
            _render_step_tracker("done", "done", "done")
    else:
        with tracker_slot.container():
            _render_step_tracker("pending", "pending", "pending")

    if not active:
        return

    analysis: AnalysisResult = active["analysis"]
    report: ReportResult = active["report"]
    triage: TriageResult = active["triage"]
    case_id: int = active["case_id"]
    saved_case = get_case(case_id)

    st.divider()

    # Triage Result Banner
    if triage.status == STATUS_NEEDS_REVIEW:
        st.warning(f"### 🚩 Triage: {triage.status}\n{triage.reason}")
    else:
        st.success(f"### ✅ Triage: {triage.status}\n{triage.reason}")

    # Step 1 Results: Image + Findings
    img_col, findings_col = st.columns([1, 1.35])
    with img_col:
        st.subheader("Analyzed Radiograph")
        st.image(active["image_bytes"], caption=active["filename"], width="stretch")
        with st.container(border=True):
            st.markdown("**Image Quality Assessment**")
            st.write(analysis.quality.summary)
            st.caption(
                f"Resolution: {analysis.quality.width}×{analysis.quality.height}px | "
                f"Contrast Std: {analysis.quality.contrast_std:.3f} | "
                f"Dynamic Range: {analysis.quality.dynamic_range:.3f}"
            )

    with findings_col:
        st.subheader("Step 1 — Top Pathology Probabilities")
        st.caption(f"Model: `{analysis.model_name}` on `{analysis.device}` (dashed lines mark 0.35–0.65 uncertainty band)")
        _render_findings_chart(analysis)

        top_table = pd.DataFrame(
            [
                {
                    "Pathology": label,
                    "Probability": f"{prob:.3f}",
                    "Percent": f"{prob * 100:.1f}%",
                }
                for label, prob in analysis.top_findings
            ]
        )
        st.dataframe(top_table, width="stretch", hide_index=True)

    st.divider()

    # Step 2 + Doctor Review Panel
    st.subheader("Step 2 & Doctor Review Panel")
    st.info(f"📋 **{REPORT_DISCLAIMER}**")

    if report.source == "fallback_template":
        st.warning(
            f"Draft generated via **deterministic fallback template** "
            f"({report.error or 'Gemini API unavailable'}). Set `GEMINI_API_KEY` in `.env` for Gemini drafting."
        )
    else:
        st.caption(f"Draft generated by Gemini model `{report.model}` using only Step 1 model outputs.")

    current_status = saved_case["status"] if saved_case else "pending"
    reviewed_at = saved_case.get("reviewed_at") if saved_case else None
    st.markdown(
        f"**Case ID:** `#{case_id}` | **Review Status:** `{current_status.upper()}`"
        + (f" | **Reviewed At (UTC):** `{reviewed_at}`" if reviewed_at else "")
    )

    edited_report = st.text_area(
        "Editable Radiology-Style Draft Report",
        key="draft_editor_text",
        height=320,
    )
    reviewer_notes = st.text_input(
        "Reviewer Notes (optional, non-PII)",
        key="reviewer_notes_text",
        placeholder="e.g., Confirmed borderline effusion score; recommend clinical correlation.",
    )

    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    with btn_col1:
        approve_clicked = st.button("✅ Approve Report", type="primary", width="stretch")
    with btn_col2:
        reject_clicked = st.button("❌ Reject Report", width="stretch")

    if approve_clicked:
        update_case_review(
            case_id,
            status="approved",
            final_report=edited_report,
            reviewer_notes=reviewer_notes,
        )
        st.success(f"Case #{case_id} marked **APPROVED** and saved to SQLite.")
        st.rerun()

    if reject_clicked:
        update_case_review(
            case_id,
            status="rejected",
            final_report=edited_report,
            reviewer_notes=reviewer_notes,
        )
        st.error(f"Case #{case_id} marked **REJECTED** and saved to SQLite.")
        st.rerun()


def main() -> None:
    load_dotenv(override=False)
    init_db()

    render_safety_banner()

    with st.sidebar:
        st.title("🫁 CXR Assist")
        st.caption("Chest X-Ray AI Research Prototype")
        page = st.radio(
            "Navigation",
            options=["Upload & Analyze", "Dashboard"],
            index=0,
        )
        st.divider()
        has_gemini_key = bool(
            (os.getenv("GEMINI_API_KEY") or "").strip()
            and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
        )
        st.markdown("**System Status**")
        st.markdown("- Vision Model: `densenet121-res224-all`")
        st.markdown(
            "- Gemini API: "
            + ("`Configured`" if has_gemini_key else "`Not set (template fallback active)`")
        )
        st.divider()
        st.caption(
            "Research prototype. Not for clinical use. Not a medical device. "
            "Use only public/de-identified datasets."
        )

    if page == "Upload & Analyze":
        render_upload_page()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
