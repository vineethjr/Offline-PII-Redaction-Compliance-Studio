"""Tests for Phase 5: Offline NLP-based PII detection and Hybrid Rule+NLP pipeline."""

from pathlib import Path
import fitz

from app.core.ingestion import ingest_document
from app.core.pii_hybrid import HybridPIIDetector
from app.core.pii_nlp import NLPPiiDetector, load_offline_spacy_model
from app.core.validators import verhoeff_compute_check_digit
from app.schemas import (
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    PageData,
    WordBox,
)


def _make_synthetic_page(text: str, page_index: int = 0) -> PageData:
    words = []
    cursor = 0
    total_len = max(1, len(text))
    for line_idx, line in enumerate(text.split("\n")):
        y0 = 0.1 + line_idx * 0.08
        y1 = y0 + 0.05
        for tok in line.split(" "):
            if not tok:
                cursor += 1
                continue
            start = text.find(tok, cursor)
            end = start + len(tok)
            cursor = end
            words.append(
                WordBox(
                    text=tok,
                    bbox=NormalizedBBox(start / total_len, y0, end / total_len, y1),
                    confidence=0.99,
                    char_start=start,
                    char_end=end,
                )
            )
        cursor += 1
    return PageData(
        page_index=page_index,
        width_pt=595.0,
        height_pt=842.0,
        width_px=1000,
        height_px=1400,
        is_scanned=False,
        full_text=text,
        words=words,
    )


def test_offline_spacy_loads_without_network():
    nlp = load_offline_spacy_model()
    assert "ner" in nlp.pipe_names


def test_nlp_person_name_and_org_detection():
    text = (
        "Patient Name: Aarav Menon\n"
        "Dr. Kavita Sharma consulted at Apollo Hospital regarding the case."
    )
    page = _make_synthetic_page(text)
    dets = NLPPiiDetector(detect_orgs=True).detect(page)

    names = [d.raw_text for d in dets if d.category == PIICategory.PERSON_NAME]
    orgs = [d.raw_text for d in dets if d.category == PIICategory.ORGANIZATION]

    assert "Aarav Menon" in names
    assert any("Kavita Sharma" in n for n in names)
    assert any("Apollo Hospital" in o for o in orgs)


def test_multiline_indian_address_and_label_exclusion():
    text = (
        "Address: Flat 4B, MG Road\n"
        "Ernakulam, Kochi - 682016\n"
        "Phone: +91 9876543210"
    )
    page = _make_synthetic_page(text)
    dets = NLPPiiDetector().detect(page)

    addrs = [d for d in dets if d.category == PIICategory.ADDRESS]
    assert len(addrs) == 1
    assert "MG Road" in addrs[0].raw_text
    assert "682016" in addrs[0].raw_text
    assert "Address:" not in addrs[0].raw_text
    assert "Phone:" not in addrs[0].raw_text


def test_form_labels_not_flagged_as_org_or_person():
    text = "PAN: ABCPE1234F\nIFSC: SBIN0001234\nUHID: UHID-2024-8891\nDOB: 12/04/1995"
    page = _make_synthetic_page(text)
    dets = NLPPiiDetector().detect(page)
    flagged_texts = {d.raw_text.rstrip(":") for d in dets}
    for label in ("PAN", "IFSC", "UHID", "DOB"):
        assert label not in flagged_texts


def test_hybrid_detector_multipage_pdf(tmp_path: Path):
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")
    pdf_path = tmp_path / "fictional_hybrid.pdf"
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text(
        (60, 70),
        (
            "Patient Name: Meera Nair\n"
            "Address: 14 Park Avenue, Kochi 682016\n"
            f"Aadhaar: {uid}\n"
            "PAN: ABCPE1234F\n"
            "DOB: 14/08/1996\n"
        ),
        fontsize=12,
    )
    p1 = doc.new_page()
    p1.insert_text(
        (60, 70),
        (
            "Employer: State Bank of India\n"
            "Mobile: +91 9876543210\n"
            "Email: meera.nair@example.org\n"
        ),
        fontsize=12,
    )
    doc.save(str(pdf_path))
    doc.close()

    hybrid = HybridPIIDetector()
    with ingest_document(pdf_path) as session:
        dets = hybrid.detect_pages(session.pages)
        cats = {d.category for d in dets}
        assert PIICategory.PERSON_NAME in cats
        assert PIICategory.ADDRESS in cats
        assert PIICategory.AADHAAR_LIKE in cats
        assert PIICategory.PAN_LIKE in cats
        assert PIICategory.DATE_OF_BIRTH in cats
        assert PIICategory.PHONE_NUMBER in cats
        assert PIICategory.EMAIL in cats

        # Ensure rule-based detections were not duplicated by NLP
        aadhaars = [d for d in dets if d.raw_text == uid]
        assert len(aadhaars) == 1
        assert aadhaars[0].method == DetectionMethod.HYBRID_CONTEXT


def test_nlp_empty_input():
    detector = NLPPiiDetector()
    assert detector.detect(PageData(0, 595.0, 842.0, 1000, 1400, False, "", [])) == []
