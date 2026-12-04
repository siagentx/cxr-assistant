"""Step 3 (Triage): Uncertainty and image-quality-based case triage logic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

UNCERTAINTY_LOW = 0.35
UNCERTAINTY_HIGH = 0.65

STATUS_NEEDS_REVIEW = "Needs doctor review"
STATUS_LIKELY_ROUTINE = "Likely routine, doctor to confirm"


@dataclass(frozen=True)
class TriageResult:
    """Structured triage decision produced after model analysis and drafting."""

    status: str
    needs_review: bool
    reason: str
    top_finding: str
    top_probability: float
    quality_poor: bool
    confidence_band: str


def _normalize_findings(
    findings: Mapping[str, float] | Iterable[tuple[str, float]],
) -> list[tuple[str, float]]:
    items = list(findings.items()) if isinstance(findings, Mapping) else list(findings)
    validated: list[tuple[str, float]] = []
    for label, prob in items:
        prob_f = float(prob)
        if not math.isfinite(prob_f) or prob_f < 0.0 or prob_f > 1.0:
            raise ValueError(
                f"Invalid probability for '{label}': {prob!r}. Expected finite value in [0.0, 1.0]."
            )
        validated.append((str(label), prob_f))
    validated.sort(key=lambda pair: pair[1], reverse=True)
    return validated


def evaluate_triage(
    findings: Mapping[str, float] | Iterable[tuple[str, float]],
    quality_poor: bool = False,
    quality_issues: list[str] | None = None,
) -> TriageResult:
    """Evaluate whether a chest X-ray case requires priority doctor review.

    Rules:
    - If no valid findings are present, mark "Needs doctor review".
    - If top probability is between 0.35 and 0.65 (inclusive) OR image quality is poor,
      mark "Needs doctor review".
    - Otherwise mark "Likely routine, doctor to confirm".
    """
    sorted_findings = _normalize_findings(findings)
    if not sorted_findings:
        return TriageResult(
            status=STATUS_NEEDS_REVIEW,
            needs_review=True,
            reason="No pathology predictions were produced; manual physician review required.",
            top_finding="None",
            top_probability=0.0,
            quality_poor=quality_poor,
            confidence_band="uncertain",
        )

    top_finding, top_prob = sorted_findings[0]
    in_uncertainty_band = UNCERTAINTY_LOW <= top_prob <= UNCERTAINTY_HIGH

    if in_uncertainty_band:
        confidence_band = "uncertain"
    elif top_prob < UNCERTAINTY_LOW:
        confidence_band = "low"
    else:
        confidence_band = "high"

    reasons: list[str] = []
    if in_uncertainty_band:
        reasons.append(
            f"Top finding '{top_finding}' probability ({top_prob:.2f}) falls within the "
            f"uncertainty range [{UNCERTAINTY_LOW:.2f}, {UNCERTAINTY_HIGH:.2f}]"
        )
    if quality_poor:
        issue_detail = (
            "; ".join(quality_issues)
            if quality_issues
            else "automated quality checks flagged image degradation"
        )
        reasons.append(f"Image quality flagged as poor ({issue_detail})")

    if reasons:
        return TriageResult(
            status=STATUS_NEEDS_REVIEW,
            needs_review=True,
            reason=". ".join(reasons) + ".",
            top_finding=top_finding,
            top_probability=top_prob,
            quality_poor=quality_poor,
            confidence_band=confidence_band,
        )

    if top_prob > UNCERTAINTY_HIGH:
        reason = (
            f"Top finding '{top_finding}' probability ({top_prob:.2f}) is above the uncertainty "
            f"band ({UNCERTAINTY_HIGH:.2f}) and image quality checks passed; doctor confirmation required."
        )
    else:
        reason = (
            f"Top finding '{top_finding}' probability ({top_prob:.2f}) is below the uncertainty "
            f"band ({UNCERTAINTY_LOW:.2f}) and image quality checks passed."
        )

    return TriageResult(
        status=STATUS_LIKELY_ROUTINE,
        needs_review=False,
        reason=reason,
        top_finding=top_finding,
        top_probability=top_prob,
        quality_poor=False,
        confidence_band=confidence_band,
    )
