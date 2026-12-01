"""Headless PySide6 UI tests for multi-doc workflow, flagged filter, overlays, redact & zip download."""

import os
from pathlib import Path
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import fitz
from PySide6.QtWidgets import QApplication

from app.core.ingestion import ingest_document
from app.core.pipeline import MultiModalPIIPipeline
from app.core.validators import verhoeff_compute_check_digit
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    ReviewStatus,
)
from app.ui.main_window import MainWindow


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_mainwindow_multidoc_review_redact_and_zip(tmp_path: Path):
    _get_qapp()
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")

    pdf1 = tmp_path / "doc1.pdf"
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text((60, 70), f"Name: Aarav Menon\nAadhaar: {uid}\nPAN: ABCPE1234F", fontsize=12)
    p1 = doc.new_page()
    p1.insert_text((60, 70), "Mobile: +91 9876543210\nEmail: aarav@example.org", fontsize=12)
    doc.save(str(pdf1))
    doc.close()

    session = ingest_document(pdf1)
    temp_dir = session.temp_dir_path
    assert temp_dir is not None and temp_dir.exists()

    detections, _ = MultiModalPIIPipeline().run(session.pages)
    assert len(detections) >= 4

    win = MainWindow()
    win.set_session_data(session, detections)

    # Page 1 of 2
    assert win.page_indicator.text().strip() == "Page 1 / 2"
    assert win.action_prev_page.isEnabled() is False
    assert win.action_next_page.isEnabled() is True
    assert win.btn_download_current.isEnabled() is False

    # Show / Hide Identified Boxes toggle
    p0_dets = [d for d in detections if d.page_index == 0]
    assert len(win.canvas._overlay_items) == len(p0_dets)
    win.action_show_boxes.setChecked(False)
    assert len(win.canvas._overlay_items) == 0
    win.action_show_boxes.setChecked(True)
    assert len(win.canvas._overlay_items) == len(p0_dets)

    # Navigate to Page 2
    win.next_page()
    assert win.page_indicator.text().strip() == "Page 2 / 2"

    # Add manual box & verify
    manual = DetectionItem(
        page_index=1,
        category=PIICategory.MANUAL_CUSTOM,
        bbox=NormalizedBBox(0.1, 0.5, 0.3, 0.6),
        confidence=1.0,
        method=DetectionMethod.MANUAL,
        rationale="Manual test",
        status=ReviewStatus.APPROVED,
    )
    win._on_manual_box_created(manual)
    assert manual in win._active_entry.detections

    # Real-time Preview Redacted toggle before redaction
    win.action_preview_redacted.setChecked(True)
    assert win.canvas._preview_redacted is True
    win.action_preview_redacted.setChecked(False)

    # Redact active document -> auto-switches to Preview Redacted & enables download
    win.redact_active_document()
    assert win.action_preview_redacted.isChecked() is True
    assert len(win._active_entry.redacted_page_bytes) == 2
    assert win.btn_download_current.isEnabled() is True
    assert win.btn_download_all.isEnabled() is True
    assert win._active_entry.leakage_passed is True

    # Test ZIP packaging
    zip_out = tmp_path / "all_redacted.zip"
    win.write_redacted_zip(zip_out)
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        assert "doc1_sanitized.pdf" in zf.namelist()

    # Flagged filter check
    win._documents[0].is_flagged = True
    win.doc_filter_combo.setCurrentIndex(1)  # "Flagged for Manual Review"
    assert win.doc_list_widget.count() == 1

    # Closing window cleans up temp dirs
    win.close()
    assert not temp_dir.exists()
