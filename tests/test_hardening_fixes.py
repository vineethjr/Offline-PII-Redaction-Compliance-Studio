"""Tests for security hardening, QR code detection, OCR Aadhaar repair, 2D table context, triage, and in-memory images."""

import json
from pathlib import Path

import cv2
import fitz
from PIL import Image, ImageDraw, ImageFont

from app.core.ingestion import ingest_document
from app.core.pii_nlp import NLPPiiDetector
from app.core.pii_regex import RuleBasedPIIDetector
from app.core.pipeline import MultiModalPIIPipeline
from app.core.redactor import redact_document
from app.core.triage import compute_page_triage
from app.core.validators import verhoeff_compute_check_digit
from app.core.verifier import verify_redacted_pdf
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    PageData,
    ReviewStatus,
    WordBox,
)
from scripts.eval_public_funsd import evaluate_funsd_sample
from app.core.ocr_engine import RapidOCREngine


def test_in_memory_ingestion_writes_zero_temp_images(tmp_path: Path):
    pdf_path = tmp_path / "mem_test.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((60, 70), "Name: Aarav Menon\nPAN: ABCPE1234F", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        assert session.pages[0].image_bytes is not None
        assert session.pages[0].image_path is None
        # Zero sensitive PNGs written to disk
        assert list(session.temp_dir_path.iterdir()) == []


def test_qr_code_detection_and_irreversible_redaction(tmp_path: Path):
    # Generate a real QR code encoding fictional PII
    qr_raw = cv2.QRCodeEncoder.create().encode("Name: Arjun Menon | UID: 456789123451")
    qr_big = cv2.resize(qr_raw, (220, 220), interpolation=cv2.INTER_NEAREST)
    qr_rgb = cv2.cvtColor(qr_big, cv2.COLOR_GRAY2RGB)
    qr_path = tmp_path / "qr.png"
    # Add white quiet zone border around QR
    bordered = cv2.copyMakeBorder(qr_rgb, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(qr_path), bordered)

    pdf_path = tmp_path / "card_with_qr.pdf"
    out_pdf = tmp_path / "card_with_qr_sanitized.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=400)
    page.insert_image(fitz.Rect(350, 60, 520, 230), filename=str(qr_path))
    page.insert_text((50, 100), "PUBLIC HEADER", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        qrs = [d for d in dets if d.category == PIICategory.QR_CODE]
        assert len(qrs) == 1
        assert qrs[0].method == DetectionMethod.CV_QR
        qrs[0].status = ReviewStatus.APPROVED

        redact_document(session, dets, out_pdf)
        report = verify_redacted_pdf(out_pdf, dets)
        assert report.passed is True


def test_pdf_hidden_channels_links_toc_embfile_scrubbed(tmp_path: Path):
    src_pdf = tmp_path / "hidden_channels.pdf"
    out_pdf = tmp_path / "hidden_channels_clean.pdf"

    doc = fitz.open()
    page = doc.new_page()
    email_rect = fitz.Rect(60, 88, 260, 108)
    page.insert_text((60, 100), "secret@example.org", fontsize=12)
    page.insert_link({"kind": fitz.LINK_URI, "from": email_rect, "uri": "mailto:secret@example.org"})
    doc.set_toc([[1, "Confidential: secret@example.org", 1]])
    doc.embfile_add("leak.txt", b"secret attachment data")
    doc.save(str(src_pdf))
    doc.close()

    with ingest_document(src_pdf) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        for d in dets:
            d.status = ReviewStatus.APPROVED
        redact_document(session, dets, out_pdf)
        report = verify_redacted_pdf(out_pdf, dets)
        assert report.passed is True, f"Leakage: {report.failures}"

    with fitz.open(str(out_pdf)) as clean:
        assert clean.embfile_count() == 0
        assert clean.get_toc() == []
        assert clean[0].get_links() == []


def test_ocr_aadhaar_repair_with_context():
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")
    # Simulate OCR confusing '8' -> 'B' and '5' -> 'S'
    corrupted = f"{uid[:3]}7 {uid[4]}912 34S1".replace("8", "B", 1)
    text = f"Aadhaar: {corrupted}"
    words = []
    cursor = 0
    for tok in text.split(" "):
        start = text.find(tok, cursor)
        end = start + len(tok)
        cursor = end
        words.append(
            WordBox(tok, NormalizedBBox(start / len(text), 0.1, end / len(text), 0.2), 0.80, start, end)
        )
    page = PageData(0, 595.0, 842.0, 1000, 1400, True, text, words)
    dets = RuleBasedPIIDetector().detect(page)
    assert any(d.category == PIICategory.AADHAAR_LIKE for d in dets)


def test_2d_table_column_header_dob_detection(tmp_path: Path):
    pdf_path = tmp_path / "table_dob.pdf"
    doc = fitz.open()
    page = doc.new_page()
    # Row 1: Column headers
    page.insert_text((60, 100), "Name", fontsize=12)
    page.insert_text((240, 100), "DOB", fontsize=12)
    # Row 2: Values directly below headers (no 'DOB' keyword on row 2!)
    page.insert_text((60, 130), "Aarav Menon", fontsize=12)
    page.insert_text((240, 130), "14/08/1996", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        dets = RuleBasedPIIDetector().detect(session.pages[0])
        dobs = [d for d in dets if d.category == PIICategory.DATE_OF_BIRTH]
        assert len(dobs) == 1
        assert dobs[0].raw_text == "14/08/1996"


def test_indian_honorific_prose_detection():
    text = "Shri Vijayan Nair submitted the form to Smt. Lakshmi Devi yesterday."
    words = []
    cursor = 0
    for tok in text.split(" "):
        start = text.find(tok, cursor)
        end = start + len(tok)
        cursor = end
        words.append(WordBox(tok, NormalizedBBox(start / len(text), 0.1, end / len(text), 0.2), 0.99, start, end))
    page = PageData(0, 595.0, 842.0, 1000, 1400, False, text, words)
    dets = NLPPiiDetector().detect(page)
    names = [d.raw_text for d in dets if d.category == PIICategory.PERSON_NAME]
    assert "Vijayan Nair" in names
    assert "Lakshmi Devi" in names


def test_dual_layer_confidence_triage():
    noisy_page = PageData(
        page_index=0,
        width_pt=595.0,
        height_pt=842.0,
        width_px=1000,
        height_px=1400,
        is_scanned=True,
        mean_ocr_confidence=0.65,
        low_conf_word_count=4,
    )
    uncertain_det = DetectionItem(
        page_index=0,
        category=PIICategory.ORGANIZATION,
        bbox=NormalizedBBox(0.1, 0.1, 0.3, 0.2),
        confidence=0.72,
        method=DetectionMethod.NLP_NER,
        raw_text="Sample Org",
    )
    triage_high = compute_page_triage(noisy_page, [uncertain_det])
    assert triage_high.risk_level == "HIGH"
    assert triage_high.low_conf_detection_count == 1

    clean_page = PageData(0, 595.0, 842.0, 1000, 1400, False, mean_ocr_confidence=1.0)
    triage_low = compute_page_triage(clean_page, [])
    assert triage_low.risk_level == "LOW"


def test_funsd_public_adapter_on_mock_sample(tmp_path: Path):
    img_path = tmp_path / "funsd_mock.png"
    ann_path = tmp_path / "funsd_mock.json"

    im = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 30), "Invoice", fill="black", font=font)
    draw.text((40, 85), "Number", fill="black", font=font)
    draw.text((40, 140), "12345", fill="black", font=font)
    im.save(str(img_path))

    ann_path.write_text(
        json.dumps({"form": [{"text": "Invoice"}, {"text": "Number"}, {"text": "12345"}]}),
        encoding="utf-8",
    )
    res = evaluate_funsd_sample(img_path, ann_path, RapidOCREngine())
    assert 0.0 <= res["cer"] <= 0.2
    assert 0.0 <= res["wer"] <= 0.5


def test_two_column_admit_card_table_no_boilerplate_false_positives(tmp_path: Path):
    """Verify 2-column government form tables redact ONLY sensitive values, not headers/labels."""
    pdf_path = tmp_path / "admit_card_like.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=500)
    page.insert_text((140, 50), "Government of India\nCity to the Applicant", fontsize=12)

    rows = [
        ("Application Number", "260520090608"),
        ("Candidate\u2019s Name", "VINEETH J"),
        ("Father\u2019s Name", "JAYAKUMAR R"),
        ("Date of Birth", "17-07-2003"),
        ("Category", "General"),
        ("Date of Examination", "14.12.2026"),
        ("City of Examination", "Ernakulam"),
    ]
    y = 120
    for lbl, val in rows:
        page.insert_text((60, y), lbl, fontsize=11)
        page.insert_text((240, y), val, fontsize=11)
        y += 26

    page.insert_text((60, 340), "Note: Candidates can email us at helpdesk@example.in for assistance.", fontsize=10)
    page.insert_text((60, 380), "IP Address : 104.28.210.121  Date and Time : 12/1/2026", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        detected_texts = {d.raw_text for d in dets}

        assert "VINEETH J" in detected_texts
        assert "JAYAKUMAR R" in detected_texts
        assert "17-07-2003" in detected_texts
        assert "260520090608" in detected_texts
        assert "104.28.210.121" in detected_texts
        assert "helpdesk@example.in" in detected_texts

        # Must NOT flag boilerplate headers, labels, or exam date
        for forbidden in (
            "Government of India",
            "Applicant",
            "General",
            "Date of Birth",
            "14.12.2026",
            "Candidate\u2019s Name",
        ):
            assert forbidden not in detected_texts


def test_embedded_signature_image_detection_and_redaction(tmp_path: Path):
    """Verify embedded signature image on a digital PDF is detected and pixel-redacted."""
    sig_img = tmp_path / "sig.png"
    im = Image.new("RGB", (240, 80), color=(240, 240, 240))
    draw = ImageDraw.Draw(im)
    draw.line([(20, 55), (60, 20), (95, 60), (140, 25), (200, 50)], fill=(20, 30, 120), width=4)
    im.save(str(sig_img))

    pdf_path = tmp_path / "doc_with_sig.pdf"
    out_pdf = tmp_path / "doc_with_sig_clean.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=500)
    page.insert_text((60, 80), "Candidate 's Name", fontsize=11)
    page.insert_text((240, 80), "VINEETH J", fontsize=11)
    page.insert_image(fitz.Rect(380, 250, 540, 310), filename=str(sig_img))
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        dets, _ = MultiModalPIIPipeline().run(session.pages)
        sigs = [d for d in dets if d.category == PIICategory.SIGNATURE]
        names = [d.raw_text for d in dets if d.category == PIICategory.PERSON_NAME]
        assert len(sigs) == 1
        assert "VINEETH J" in names
        for d in dets:
            d.status = ReviewStatus.APPROVED
        redact_document(session, dets, out_pdf)
        assert verify_redacted_pdf(out_pdf, dets).passed is True

