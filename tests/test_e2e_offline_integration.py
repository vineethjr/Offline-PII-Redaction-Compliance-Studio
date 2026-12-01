"""Phase 10: End-to-end integration test with outbound network sockets blocked."""

import socket
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

from app.config import enforce_offline_env
from app.core.ingestion import ingest_document
from app.core.pipeline import MultiModalPIIPipeline
from app.core.redactor import redact_document
from app.core.validators import verhoeff_compute_check_digit
from app.core.verifier import verify_redacted_pdf
from app.schemas import (
    AuditRecord,
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    ReviewStatus,
)
from app.storage.database import AuditDatabase
from app.storage.report_export import export_summary_pdf

FIXTURE_PORTRAIT = Path(__file__).resolve().parent / "fixtures" / "fictional_portrait.jpg"


def test_full_pipeline_zero_network_e2e(tmp_path: Path, monkeypatch):
    """Prove the entire workflow runs 100% offline with all network sockets blocked."""
    enforce_offline_env()

    def _block_network(*args, **kwargs):
        raise RuntimeError("Outbound network access is forbidden in offline mode!")

    monkeypatch.setattr(socket.socket, "connect", _block_network)

    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")

    # Build Page 2 scanned image
    scan_img = tmp_path / "p2_scan.png"
    im = Image.new("RGB", (1000, 380), color="white")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 40), "PUBLIC ANNEXURE", fill="black", font=font)
    draw.text((40, 110), "Mobile: +91 98765 43210", fill="black", font=font)
    draw.text((40, 170), "Email: meera.nair@example.org", fill="black", font=font)
    draw.text((40, 230), "Invoice Date: 01/12/2026", fill="black", font=font)
    im.save(str(scan_img))

    # Build mixed 2-page PDF (Page 0 digital + portrait, Page 1 scanned)
    src_pdf = tmp_path / "mixed_fictional_case.pdf"
    doc = fitz.open()
    p0 = doc.new_page(width=595, height=500)
    p0.insert_image(fitz.Rect(420, 40, 550, 170), filename=str(FIXTURE_PORTRAIT))
    p0.insert_text(
        (50, 60),
        (
            "PUBLIC COMPLIANCE HEADER\n"
            "Patient Name: Meera Nair\n"
            "Address: 14 Park Avenue, Kochi 682016\n"
            f"Aadhaar: {uid}\n"
            "PAN: ABCPE1234F\n"
            "DOB: 14/08/1996\n"
            "Account No: 123456789012   IFSC: SBIN0001234\n"
            "UHID: UHID-2024-8891\n"
        ),
        fontsize=11,
    )
    p1 = doc.new_page(width=595, height=240)
    p1.insert_image(p1.rect, filename=str(scan_img))
    doc.set_metadata({"author": "Sensitive Clinic", "title": "Patient Record"})
    doc.save(str(src_pdf))
    doc.close()

    out_pdf = tmp_path / "mixed_sanitized.pdf"
    summary_pdf = tmp_path / "mixed_summary.pdf"
    db = AuditDatabase(db_path=tmp_path / "e2e_audit.db")

    temp_dir = None
    with ingest_document(src_pdf) as session:
        temp_dir = session.temp_dir_path
        assert len(session.pages) == 2
        assert session.pages[0].is_scanned is False
        assert session.pages[1].is_scanned is True

        detections, elapsed = MultiModalPIIPipeline().run(session.pages)
        assert len(detections) >= 9

        # Simulate human-in-the-loop review: approve all except EMAIL (rejected) + add manual box
        for d in detections:
            if d.category == PIICategory.EMAIL:
                d.status = ReviewStatus.REJECTED
            else:
                d.status = ReviewStatus.APPROVED

        detections.append(
            DetectionItem(
                page_index=0,
                category=PIICategory.MANUAL_CUSTOM,
                bbox=NormalizedBBox(0.08, 0.80, 0.25, 0.86),
                confidence=1.0,
                method=DetectionMethod.MANUAL,
                rationale="Manual signature box",
                status=ReviewStatus.APPROVED,
            )
        )

        redact_document(session, detections, out_pdf)
        leakage = verify_redacted_pdf(out_pdf, detections)
        assert leakage.passed is True, f"Leakage failures: {leakage.failures}"

        cat_counts = {}
        for d in detections:
            cat_counts[d.category.value] = cat_counts.get(d.category.value, 0) + 1

        rec = AuditRecord(
            document_id=session.document_id,
            document_sha256=session.source_sha256,
            page_count=len(session.pages),
            detected_count=len(detections),
            approved_count=sum(1 for d in detections if d.status == ReviewStatus.APPROVED),
            rejected_count=sum(1 for d in detections if d.status == ReviewStatus.REJECTED),
            categories_detected=cat_counts,
            processing_duration_sec=elapsed,
            export_status="SUCCESS",
            leakage_check_passed=leakage.passed,
        )
        db.log_record(rec)
        export_summary_pdf(rec, leakage, summary_pdf)

    # Temp directory must be purged
    assert temp_dir is not None and not temp_dir.exists()
    assert out_pdf.is_file() and summary_pdf.is_file()

    # Audit DB must contain no raw PII
    db_bytes = (tmp_path / "e2e_audit.db").read_bytes()
    assert uid.encode() not in db_bytes
    assert b"ABCPE1234F" not in db_bytes
    assert b"Meera Nair" not in db_bytes

    # Public header must survive in sanitized PDF
    with fitz.open(str(out_pdf)) as clean_doc:
        assert "PUBLIC COMPLIANCE HEADER" in clean_doc[0].get_text("text")
        assert uid not in clean_doc[0].get_text("text")
        assert "ABCPE1234F" not in clean_doc[0].get_text("text")
