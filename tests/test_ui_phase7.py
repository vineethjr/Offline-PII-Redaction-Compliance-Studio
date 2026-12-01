"""Headless PySide6 UI tests for Phase 7: Canvas, ReviewPanel, Navigation & Cleanup."""

import os
from pathlib import Path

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


def test_mainwindow_canvas_review_navigation_and_cleanup(tmp_path: Path):
    _get_qapp()
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")

    pdf_path = tmp_path / "fictional_ui_test.pdf"
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text((60, 70), f"Name: Aarav Menon\nAadhaar: {uid}\nPAN: ABCPE1234F", fontsize=12)
    p1 = doc.new_page()
    p1.insert_text((60, 70), "Mobile: +91 9876543210\nEmail: aarav@example.org", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    session = ingest_document(pdf_path)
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
    assert win.action_export.isEnabled() is False  # None approved yet

    # Canvas should have 1 pixmap + overlays for page 0
    p0_dets = [d for d in detections if d.page_index == 0]
    assert len(win.canvas._overlay_items) == len(p0_dets)

    # Approve first detection -> Export button becomes enabled
    win.review_panel.btn_approve.click()
    assert detections[0].status == ReviewStatus.APPROVED
    assert win.action_export.isEnabled() is True

    # Reject first detection -> Export button disables again
    win.review_panel.btn_reject.click()
    assert detections[0].status == ReviewStatus.REJECTED
    assert win.action_export.isEnabled() is False

    # Navigate to Page 2
    win.next_page()
    assert win.page_indicator.text().strip() == "Page 2 / 2"
    assert win.action_prev_page.isEnabled() is True
    assert win.action_next_page.isEnabled() is False
    p1_dets = [d for d in detections if d.page_index == 1]
    assert len(win.canvas._overlay_items) == len(p1_dets)

    # Add a manual box and verify it is auto-approved and removable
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
    assert manual in win._detections
    assert win.action_export.isEnabled() is True

    win.review_panel.select_detection(manual.detection_id)
    assert win.review_panel.btn_remove.isEnabled() is True
    win.review_panel.btn_remove.click()
    assert manual not in win._detections

    # Closing window must clean up temp directory
    win.close()
    assert not temp_dir.exists()
