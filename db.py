"""SQLite persistence layer for CXR Assist cases and clinician review decisions."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "cxr_assist.db"
VALID_REVIEW_STATUSES = ("pending", "approved", "rejected")


def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the cases table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                reviewed_at TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                top_finding TEXT NOT NULL,
                top_probability REAL NOT NULL,
                findings_json TEXT NOT NULL,
                quality_json TEXT NOT NULL,
                triage_status TEXT NOT NULL,
                triage_reason TEXT NOT NULL,
                report_source TEXT NOT NULL,
                draft_report TEXT NOT NULL,
                final_report TEXT NOT NULL,
                reviewer_notes TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.commit()


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_case(
    *,
    filename: str,
    top_finding: str,
    top_probability: float,
    findings: dict[str, float],
    quality: dict[str, Any],
    triage_status: str,
    triage_reason: str,
    report_source: str,
    draft_report: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a newly processed case in 'pending' status and return its row ID."""
    init_db(db_path)
    now = utc_now_iso()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO cases (
                filename, created_at, reviewed_at, status,
                top_finding, top_probability, findings_json, quality_json,
                triage_status, triage_reason, report_source,
                draft_report, final_report, reviewer_notes
            )
            VALUES (?, ?, NULL, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, '')
            """,
            (
                filename,
                now,
                top_finding,
                float(top_probability),
                json.dumps(findings),
                json.dumps(quality),
                triage_status,
                triage_reason,
                report_source,
                draft_report,
                draft_report,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_case_review(
    case_id: int,
    *,
    status: str,
    final_report: str,
    reviewer_notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist clinician approval or rejection and edited report text."""
    if status not in VALID_REVIEW_STATUSES:
        raise ValueError(f"Invalid review status '{status}'. Must be one of {VALID_REVIEW_STATUSES}.")
    init_db(db_path)
    reviewed_at = utc_now_iso() if status in ("approved", "rejected") else None
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE cases
            SET status = ?,
                final_report = ?,
                reviewer_notes = ?,
                reviewed_at = ?
            WHERE id = ?
            """,
            (status, final_report, reviewer_notes.strip(), reviewed_at, int(case_id)),
        )
        conn.commit()
        if cursor.rowcount == 0:
            raise ValueError(f"Case ID {case_id} not found.")


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    record["findings"] = json.loads(record.pop("findings_json"))
    record["quality"] = json.loads(record.pop("quality_json"))
    return record


def get_case(case_id: int, db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch a single case by ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (int(case_id),)).fetchone()
    return _deserialize_row(row) if row is not None else None


def list_cases(limit: int = 500, db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return processed cases ordered newest-first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM cases ORDER BY datetime(created_at) DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_deserialize_row(row) for row in rows]
