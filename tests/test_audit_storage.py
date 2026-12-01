"""Tests for Phase 9: Privacy-safe SQLite audit database, reports, and AuditHistoryDialog."""

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import fitz
from PySide6.QtWidgets import QApplication

from app.core.verifier import LeakageReport
from app.schemas import AuditRecord
from app.storage.database import AuditDatabase
from app.storage.report_export import export_summary_json, export_summary_pdf
from app.ui.audit_dialog import AuditHistoryDialog


def test_audit_database_privacy_and_crud(tmp_path: Path):
    db_path = tmp_path / "test_audit.db"
    db = AuditDatabase(db_path=db_path)

    rec = AuditRecord(
        document_id="doc-uuid-1234",
        document_sha256="deadbeef" * 8,
        page_count=3,
        detected_count=7,
        approved_count=6,
        rejected_count=1,
        categories_detected={"AADHAAR_LIKE": 1, "PERSON_NAME": 4, "FACE": 2},
        processing_duration_sec=1.85,
        export_status="SUCCESS",
        leakage_check_passed=True,
    )
    db.log_record(rec)

    fetched = db.get_record("doc-uuid-1234")
    assert fetched is not None
    assert fetched.approved_count == 6
    assert fetched.leakage_check_passed is True
    assert fetched.categories_detected["FACE"] == 2

    all_recs = db.list_records()
    assert len(all_recs) == 1

    # Ensure no raw PII or file paths were persisted in SQLite bytes
    raw_bytes = db_path.read_bytes()
    assert b"ABCPE1234F" not in raw_bytes
    assert b"raw_text" not in raw_bytes


def test_summary_json_and_pdf_export(tmp_path: Path):
    rec = AuditRecord(
        document_id="doc-uuid-9999",
        document_sha256="cafebabe" * 8,
        page_count=2,
        detected_count=4,
        approved_count=4,
        rejected_count=0,
        categories_detected={"PAN_LIKE": 1, "EMAIL": 1, "FACE": 2},
        processing_duration_sec=0.92,
        export_status="SUCCESS",
        leakage_check_passed=True,
    )
    report = LeakageReport(passed=True, checks_run=8, failures=[])

    json_path = export_summary_json(rec, tmp_path / "summary.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["document_id"] == "doc-uuid-9999"
    assert data["leakage_check_passed"] is True

    pdf_path = export_summary_pdf(rec, report, tmp_path / "summary.pdf")
    assert pdf_path.is_file()
    with fitz.open(str(pdf_path)) as doc:
        assert len(doc) == 1
        text = doc[0].get_text("text")
        assert "OFFLINE PII REDACTION" in text
        assert "PASSED (8 checks)" in text


def test_audit_history_dialog_displays_records(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    db = AuditDatabase(db_path=tmp_path / "ui_audit.db")
    db.log_record(
        AuditRecord(
            document_id="doc-ui-1",
            document_sha256="12345678" * 8,
            page_count=1,
            detected_count=2,
            approved_count=2,
            rejected_count=0,
            categories_detected={"PHONE_NUMBER": 2},
            processing_duration_sec=0.5,
            export_status="SUCCESS",
            leakage_check_passed=True,
        )
    )
    dlg = AuditHistoryDialog(db)
    assert dlg.table.rowCount() == 1
    assert dlg.table.item(0, 8).text() == "PASSED"
    dlg.close()
