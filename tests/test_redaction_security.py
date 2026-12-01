"""Security & leakage tests for Phase 8: Irreversible PDF/Image redaction."""

from pathlib import Path
import fitz
from PIL import Image, ImageDraw, ImageFont

from app.core.ingestion import ingest_document
from app.core.pipeline import MultiModalPIIPipeline
from app.core.redactor import redact_document
from app.core.validators import verhoeff_compute_check_digit
from app.core.verifier import verify_redacted_pdf
from app.schemas import PIICategory, ReviewStatus

FIXTURE_PORTRAIT = Path(__file__).resolve().parent / "fixtures" / "fictional_portrait.jpg"


def test_digital_pdf_irreversible_redaction_and_rejected_preserved(tmp_path: Path):
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")
    src_pdf = tmp_path / "digital_sensitive.pdf"
    out_pdf = tmp_path / "digital_sanitized.pdf"

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (60, 70),
        (
            "PUBLIC COMPLIANCE HEADER\n"
            f"Aadhaar: {uid}\n"
            "PAN: ABCPE1234F\n"
            "Email: aarav.menon@example.org\n"
        ),
        fontsize=12,
    )
    doc.set_metadata({"author": "Confidential HR", "title": "Internal KYC"})
    doc.save(str(src_pdf))
    doc.close()

    with ingest_document(src_pdf) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        # Approve Aadhaar and PAN, explicitly REJECT Email to test selective redaction
        for d in dets:
            if d.category in (PIICategory.AADHAAR_LIKE, PIICategory.PAN_LIKE):
                d.status = ReviewStatus.APPROVED
            elif d.category == PIICategory.EMAIL:
                d.status = ReviewStatus.REJECTED

        redact_document(session, dets, out_pdf)
        report = verify_redacted_pdf(out_pdf, dets)

    assert report.passed is True, f"Leakage detected: {report.failures}"
    assert report.checks_run >= 6

    with fitz.open(str(out_pdf)) as clean_doc:
        assert all(not v for k, v in (clean_doc.metadata or {}).items() if k != "format")
        clean_page = clean_doc[0]
        extracted = clean_page.get_text("text")
        assert "PUBLIC COMPLIANCE HEADER" in extracted
        assert uid not in extracted
        assert "ABCPE1234F" not in extracted
        assert clean_page.search_for(uid) == []
        assert clean_page.search_for("ABCPE1234F") == []
        # Rejected item must remain intact
        assert "aarav.menon@example.org" in extracted


def test_multimodal_face_and_text_redaction(tmp_path: Path):
    assert FIXTURE_PORTRAIT.is_file()
    uid = "34567891234" + verhoeff_compute_check_digit("34567891234")
    src_pdf = tmp_path / "id_card.pdf"
    out_pdf = tmp_path / "id_card_sanitized.pdf"

    doc = fitz.open()
    page = doc.new_page(width=595, height=400)
    page.insert_image(fitz.Rect(40, 60, 190, 210), filename=str(FIXTURE_PORTRAIT))
    page.insert_text(
        (220, 90),
        f"SAMPLE CARD\nName: Arjun Menon\nAadhaar: {uid}\nPAN: ABCPE1234F\n",
        fontsize=12,
    )
    doc.save(str(src_pdf))
    doc.close()

    with ingest_document(src_pdf) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        assert any(d.category == PIICategory.FACE for d in dets)
        for d in dets:
            d.status = ReviewStatus.APPROVED

        redact_document(session, dets, out_pdf)
        report = verify_redacted_pdf(out_pdf, dets)

    assert report.passed is True, f"Leakage detected: {report.failures}"


def test_png_image_redaction_exports_verified_pdf(tmp_path: Path):
    img_path = tmp_path / "scan.png"
    out_pdf = tmp_path / "scan_sanitized.pdf"

    im = Image.new("RGB", (900, 300), color="white")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 60), "PUBLIC NOTICE", fill="black", font=font)
    draw.text((40, 130), "PAN: ABCPE1234F", fill="black", font=font)
    im.save(str(img_path))

    with ingest_document(img_path) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        pans = [d for d in dets if d.category == PIICategory.PAN_LIKE]
        assert len(pans) == 1
        pans[0].status = ReviewStatus.APPROVED

        redact_document(session, dets, out_pdf)
        # Note: for scanned/image PDFs, verify pixel destruction too
        pans[0].raw_text = ""  # pixel check
        report = verify_redacted_pdf(out_pdf, dets)
        assert report.passed is True

    # Re-run OCR on the exported sanitized PDF to confirm PAN is unreadable
    with ingest_document(out_pdf) as check_session:
        assert "ABCPE1234F" not in check_session.pages[0].full_text
        assert "PUBLIC" in check_session.pages[0].full_text
