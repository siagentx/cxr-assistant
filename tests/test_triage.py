"""Unit tests for CXR Assist triage rules, report fallback, and SQLite persistence."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from db import create_case, get_case, init_db, list_cases, update_case_review
from pipeline.report import REPORT_DISCLAIMER, draft_report
from pipeline.triage import (
    STATUS_LIKELY_ROUTINE,
    STATUS_NEEDS_REVIEW,
    evaluate_triage,
)


def test_triage_uncertainty_band_flags_needs_review() -> None:
    for prob in (0.35, 0.50, 0.65):
        result = evaluate_triage(
            {"Effusion": prob, "Pneumonia": 0.12},
            quality_poor=False,
        )
        assert result.status == STATUS_NEEDS_REVIEW
        assert result.needs_review is True
        assert result.confidence_band == "uncertain"
        assert result.top_finding == "Effusion"
        assert math.isclose(result.top_probability, prob)


def test_triage_below_uncertainty_band_is_likely_routine() -> None:
    result = evaluate_triage(
        {"Cardiomegaly": 0.349, "Effusion": 0.10},
        quality_poor=False,
    )
    assert result.status == STATUS_LIKELY_ROUTINE
    assert result.needs_review is False
    assert result.confidence_band == "low"


def test_triage_above_uncertainty_band_with_good_quality_is_likely_routine() -> None:
    result = evaluate_triage(
        {"Pneumonia": 0.651, "Atelectasis": 0.25},
        quality_poor=False,
    )
    assert result.status == STATUS_LIKELY_ROUTINE
    assert result.needs_review is False
    assert result.confidence_band == "high"


def test_triage_poor_image_quality_overrides_to_needs_review() -> None:
    result = evaluate_triage(
        {"Pneumonia": 0.10, "Effusion": 0.05},
        quality_poor=True,
        quality_issues=["low contrast", "low resolution"],
    )
    assert result.status == STATUS_NEEDS_REVIEW
    assert result.needs_review is True
    assert result.quality_poor is True
    assert "low contrast" in result.reason


def test_triage_empty_findings_flags_needs_review() -> None:
    result = evaluate_triage({}, quality_poor=False)
    assert result.status == STATUS_NEEDS_REVIEW
    assert result.needs_review is True


def test_triage_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError):
        evaluate_triage({"Effusion": 1.25})
    with pytest.raises(ValueError):
        evaluate_triage({"Effusion": -0.05})
    with pytest.raises(ValueError):
        evaluate_triage({"Effusion": float("nan")})


def test_report_fallback_contains_required_sections_and_disclaimer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = draft_report(
        findings={"Effusion": 0.48, "Pneumonia": 0.22, "Cardiomegaly": 0.15},
        quality_summary="Acceptable (512x512px, contrast std=0.22, range=0.81).",
    )
    assert res.source == "fallback_template"
    assert REPORT_DISCLAIMER in res.text
    for heading in ("## Technique", "## Findings", "## Impression", "## Recommendation"):
        assert heading in res.text


def test_db_create_and_review_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cxr.db"
    init_db(db_file)

    case_id = create_case(
        filename="sample_01.png",
        top_finding="Effusion",
        top_probability=0.52,
        findings={"Effusion": 0.52, "Pneumonia": 0.14},
        quality={"is_poor": False, "issues": []},
        triage_status=STATUS_NEEDS_REVIEW,
        triage_reason="Probability in uncertainty zone",
        report_source="fallback_template",
        draft_report="Initial draft",
        db_path=db_file,
    )

    created = get_case(case_id, db_path=db_file)
    assert created is not None
    assert created["status"] == "pending"
    assert created["reviewed_at"] is None

    update_case_review(
        case_id,
        status="approved",
        final_report="Edited & approved report",
        reviewer_notes="Looks consistent.",
        db_path=db_file,
    )

    updated = get_case(case_id, db_path=db_file)
    assert updated is not None
    assert updated["status"] == "approved"
    assert updated["final_report"] == "Edited & approved report"
    assert updated["reviewer_notes"] == "Looks consistent."
    assert updated["reviewed_at"] is not None
    assert len(list_cases(db_path=db_file)) == 1


def test_analyze_rejects_corrupt_image() -> None:
    from pipeline.analyze import analyze_image

    with pytest.raises(ValueError, match="Unable to decode image"):
        analyze_image(b"not-a-valid-image-file")

    with pytest.raises(ValueError, match="empty"):
        analyze_image(b"")


def test_assess_image_quality_flags_low_res_flat_image() -> None:
    import io
    from PIL import Image
    from pipeline.analyze import assess_image_quality

    tiny_flat = Image.new("L", (64, 64), color=128)
    buf = io.BytesIO()
    tiny_flat.save(buf, format="PNG")
    report, _ = assess_image_quality(Image.open(io.BytesIO(buf.getvalue())))
    assert report.is_poor is True
    assert any("low resolution" in issue for issue in report.issues)
    assert any("low contrast" in issue for issue in report.issues)


def test_report_falls_back_when_gemini_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")

    class _BrokenModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("Simulated API outage")

    class _BrokenClient:
        def __init__(self, api_key: str):
            self.models = _BrokenModels()

    fake_types = types.SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    fake_genai = types.SimpleNamespace(Client=_BrokenClient, types=fake_types)
    fake_google = types.SimpleNamespace(genai=fake_genai)

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    res = draft_report(
        findings={"Pneumonia": 0.77, "Effusion": 0.21},
        quality_summary="Acceptable (512x512px).",
    )
    assert res.source == "fallback_template"
    assert "Simulated API outage" in (res.error or "")
    assert REPORT_DISCLAIMER in res.text

