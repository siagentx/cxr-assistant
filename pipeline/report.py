"""Step 2 (Draft): Generate a structured radiology-style draft report via Gemini API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from dotenv import load_dotenv

REPORT_DISCLAIMER = "AI-generated draft, requires physician verification"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


@dataclass(frozen=True)
class ReportResult:
    """Drafted radiology-style report and generation metadata."""

    text: str
    source: str  # "gemini" or "fallback_template"
    model: str
    error: str | None = None


def _format_findings_for_prompt(
    findings: Mapping[str, float],
    top_n: int = 8,
) -> str:
    sorted_items = sorted(findings.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return "\n".join(f"- {label}: {prob:.3f} ({prob * 100:.1f}%)" for label, prob in sorted_items)


def _build_prompt(
    findings: Mapping[str, float],
    quality_summary: str,
    model_name: str,
) -> str:
    findings_block = _format_findings_for_prompt(findings)
    return (
        "You are an AI assistant drafting a research-only chest radiograph report.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Use ONLY the automated model pathology probabilities and image quality notes below.\n"
        "2. Do NOT invent patient age, sex, symptoms, clinical history, lateral views, comparison/prior studies, lines/tubes, or anatomical details that are not directly stated in the model output.\n"
        "3. Express uncertainty appropriately using probability magnitudes (e.g., low < 0.35, borderline/uncertain 0.35-0.65, elevated > 0.65).\n"
        "4. Include the exact banner at the very top:\n"
        f"   **{REPORT_DISCLAIMER}**\n"
        "5. Use exactly these four markdown headings in order:\n"
        "   ## Technique\n"
        "   ## Findings\n"
        "   ## Impression\n"
        "   ## Recommendation\n\n"
        f"Model: {model_name}\n"
        f"Image Quality Assessment: {quality_summary}\n"
        "Top Pathology Probabilities:\n"
        f"{findings_block}\n"
    )


def _ensure_disclaimer(report_text: str) -> str:
    cleaned = report_text.strip()
    if REPORT_DISCLAIMER.lower() not in cleaned.lower():
        cleaned = f"**{REPORT_DISCLAIMER}**\n\n{cleaned}"
    return cleaned


def _build_fallback_report(
    findings: Mapping[str, float],
    quality_summary: str,
    model_name: str,
    reason: str,
) -> str:
    sorted_items = sorted(findings.items(), key=lambda x: x[1], reverse=True)
    top_6 = sorted_items[:6]
    elevated = [(k, v) for k, v in sorted_items if v >= 0.50]
    borderline = [(k, v) for k, v in sorted_items if 0.35 <= v < 0.50]

    findings_lines = [
        f"- **{label}**: predicted probability `{prob:.2f}` ({prob * 100:.1f}%)"
        for label, prob in top_6
    ]

    if elevated:
        impression_lines = [
            f"- Elevated model score(s): "
            + ", ".join(f"{k} ({v:.2f})" for k, v in elevated[:4])
            + "."
        ]
    elif borderline:
        impression_lines = [
            "- Borderline/uncertain model score(s): "
            + ", ".join(f"{k} ({v:.2f})" for k, v in borderline[:4])
            + "; no high-confidence (>0.50) pathology prediction."
        ]
    else:
        top_label, top_val = top_6[0] if top_6 else ("None", 0.0)
        impression_lines = [
            f"- All evaluated pathology scores are below 0.35 (highest: {top_label} at {top_val:.2f})."
        ]

    if "poor" in quality_summary.lower():
        impression_lines.append(f"- Image quality note: {quality_summary}")

    return (
        f"**{REPORT_DISCLAIMER}**\n\n"
        "## Technique\n"
        f"Single-image automated frontal chest radiograph screening via `{model_name}` "
        "(224x224 normalized input). No clinical history or prior studies provided. "
        f"Image quality check: {quality_summary} "
        f"(Drafted using deterministic fallback template: {reason}).\n\n"
        "## Findings\n"
        "Top automated pathology probability outputs:\n"
        + "\n".join(findings_lines)
        + "\n\n"
        "## Impression\n"
        + "\n".join(impression_lines)
        + "\n\n"
        "## Recommendation\n"
        "- Physician review and clinical correlation are required before any interpretation.\n"
        "- If image quality was flagged or scores fall in the uncertain band (0.35–0.65), "
        "consider dedicated radiologist evaluation and repeat imaging if clinically indicated.\n"
    )


def draft_report(
    findings: Mapping[str, float],
    quality_summary: str,
    model_name: str = "torchxrayvision densenet121-res224-all",
) -> ReportResult:
    """Draft a structured radiology-style report using Gemini API with template fallback."""
    load_dotenv(override=False)
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    if not api_key or api_key == "your_gemini_api_key_here":
        fallback_reason = "GEMINI_API_KEY not configured"
        return ReportResult(
            text=_build_fallback_report(findings, quality_summary, model_name, fallback_reason),
            source="fallback_template",
            model="deterministic-template",
            error=fallback_reason,
        )

    prompt = _build_prompt(findings, quality_summary, model_name)
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=700,
            ),
        )
        generated_text = (getattr(response, "text", None) or "").strip()
        if not generated_text:
            raise RuntimeError("Gemini API returned an empty response.")

        return ReportResult(
            text=_ensure_disclaimer(generated_text),
            source="gemini",
            model=gemini_model,
            error=None,
        )
    except Exception as exc:  # noqa: BLE001 - graceful fallback required on any API failure
        err_msg = f"{type(exc).__name__}: {exc}"
        return ReportResult(
            text=_build_fallback_report(findings, quality_summary, model_name, "Gemini API unavailable"),
            source="fallback_template",
            model="deterministic-template",
            error=err_msg,
        )
