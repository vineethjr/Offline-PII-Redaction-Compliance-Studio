"""Comprehensive tests for Phase 4: Rule-based & checksum-validated PII detection."""

from pathlib import Path
import fitz

from app.core.ingestion import ingest_document
from app.core.pii_regex import RuleBasedPIIDetector
from app.core.validators import (
    RuleDetectorConfig,
    is_valid_aadhaar_like,
    verhoeff_compute_check_digit,
)
from app.schemas import (
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    PageData,
    ReviewStatus,
    WordBox,
)


def _make_synthetic_page(text: str, page_index: int = 0) -> PageData:
    """Build a synthetic PageData with proportional horizontal WordBox layout."""
    words = []
    cursor = 0
    total_len = max(1, len(text))
    for tok in text.split(" "):
        if not tok:
            cursor += 1
            continue
        start = text.find(tok, cursor)
        end = start + len(tok)
        cursor = end
        x0 = start / total_len
        x1 = end / total_len
        words.append(
            WordBox(
                text=tok,
                bbox=NormalizedBBox(x0, 0.1, x1, 0.2),
                confidence=0.99,
                char_start=start,
                char_end=end,
            )
        )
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


def _valid_fictional_aadhaar(prefix11: str = "23456789123") -> str:
    return prefix11 + verhoeff_compute_check_digit(prefix11)


def test_aadhaar_verhoeff_and_spacing():
    valid_uid = _valid_fictional_aadhaar("23456789123")
    spaced_uid = f"{valid_uid[:4]} {valid_uid[4:8]} {valid_uid[8:]}"
    # Flip last digit -> invalid Verhoeff checksum
    bad_last = str((int(valid_uid[-1]) + 1) % 10)
    invalid_uid = f"{valid_uid[:4]} {valid_uid[4:8]} {valid_uid[8:11]}{bad_last}"

    text = f"Aadhaar: {spaced_uid} | Invalid: {invalid_uid} | StartsOne: 1234 5678 9012"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    aadhaars = [d for d in dets if d.category == PIICategory.AADHAAR_LIKE]
    assert len(aadhaars) == 1
    assert aadhaars[0].raw_text == spaced_uid
    assert aadhaars[0].method == DetectionMethod.HYBRID_CONTEXT
    assert aadhaars[0].status == ReviewStatus.PENDING
    assert "not identity proof" in aadhaars[0].rationale
    # Must NOT also trigger a 10-digit phone detection inside the Aadhaar
    assert not any(d.category == PIICategory.PHONE_NUMBER for d in dets)


def test_pan_format_and_ocr_repair():
    text = "PAN: ABCPE1234F | Bad4th: ABCDZ1234F | PAN OCR: ABCPE123OF"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    pans = [d for d in dets if d.category == PIICategory.PAN_LIKE]
    assert [p.raw_text for p in pans] == ["ABCPE1234F", "ABCPE123OF"]


def test_phone_valid_and_invalid():
    text = "Call +91 98765 43210 or 09123456789; ignore landline 04842551234 and 5123456789"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    phones = [d for d in dets if d.category == PIICategory.PHONE_NUMBER]
    assert [p.raw_text for p in phones] == ["+91 98765 43210", "09123456789"]


def test_email_valid_and_invalid():
    text = "Contact meera.nair@example.org; invalid: user@.com @domain.com bad..dot@example.com"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    emails = [d for d in dets if d.category == PIICategory.EMAIL]
    assert [e.raw_text for e in emails] == ["meera.nair@example.org"]


def test_dob_requires_context_and_ignores_unrelated_dates():
    text = "DOB: 14/08/1996 | Invoice Date: 01/12/2026 | Issued on 10-03-2022"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    dobs = [d for d in dets if d.category == PIICategory.DATE_OF_BIRTH]
    assert len(dobs) == 1
    assert dobs[0].raw_text == "14/08/1996"


def test_configurable_bank_and_medical_ids():
    text = "Account No: 123456789012 IFSC: SBIN0001234 | UHID: UHID-2024-8891 | Order: 998877665544"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)

    bank_items = [d for d in dets if d.category == PIICategory.BANK_ACCOUNT]
    med_items = [d for d in dets if d.category == PIICategory.MEDICAL_ID]
    assert sorted(b.raw_text for b in bank_items) == ["123456789012", "SBIN0001234"]
    assert [m.raw_text for m in med_items] == ["UHID-2024-8891"]

    # Custom config test (e.g. shorter 8-digit bank account allowed)
    cfg = RuleDetectorConfig(bank_account_min_digits=8)
    custom_page = _make_synthetic_page("Bank A/C: 87654321")
    custom_dets = RuleBasedPIIDetector(cfg).detect(custom_page)
    assert len(custom_dets) == 1 and custom_dets[0].category == PIICategory.BANK_ACCOUNT


def test_tight_subword_bbox_clipping_excludes_label():
    # Simulate a single WordBox where label and value are glued together: "DOB:14/08/1996,"
    text = "DOB:14/08/1996,"
    page = _make_synthetic_page(text)
    dets = RuleBasedPIIDetector().detect(page)
    assert len(dets) == 1
    det = dets[0]
    assert det.raw_text == "14/08/1996"
    # Label "DOB:" is chars 0..4 out of 15 -> x0 must be ~4/15, not 0.0
    assert det.bbox.x0 > 0.25
    # Trailing comma is char 14..15 -> x1 must be ~14/15, not 1.0
    assert det.bbox.x1 < 0.96


def test_multiple_pii_in_same_sentence_and_determinism():
    uid = _valid_fictional_aadhaar("34567891234")
    text = (
        f"Reach Arjun at +91 98765 43210 or arjun@example.in, "
        f"PAN ABCPE1234F, UID {uid}, DOB: 05-06-1994."
    )
    page = _make_synthetic_page(text)
    detector = RuleBasedPIIDetector()
    run1 = detector.detect(page)
    run2 = detector.detect(page)

    assert len(run1) == 5
    assert [(d.category, d.raw_text, d.char_start, d.char_end, d.bbox) for d in run1] == [
        (d.category, d.raw_text, d.char_start, d.char_end, d.bbox) for d in run2
    ]


def test_multipage_pdf_and_exact_word_bbox_alignment(tmp_path: Path):
    uid = _valid_fictional_aadhaar("45678912345")
    pdf_path = tmp_path / "fictional_kyc.pdf"
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text((72, 100), f"Name: Priya Nair\nPAN: ABCPE1234F\nAadhaar: {uid}", fontsize=12)
    p1 = doc.new_page()
    p1.insert_text((72, 100), "Mobile: +91 9876543210\nEmail: priya.nair@example.org\nDOB: 12/04/1995", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    detector = RuleBasedPIIDetector()
    with ingest_document(pdf_path) as session:
        dets = detector.detect_pages(session.pages)
        assert len(dets) == 5
        p0_cats = {d.category for d in dets if d.page_index == 0}
        p1_cats = {d.category for d in dets if d.page_index == 1}
        assert p0_cats == {PIICategory.PAN_LIKE, PIICategory.AADHAAR_LIKE}
        assert p1_cats == {PIICategory.PHONE_NUMBER, PIICategory.EMAIL, PIICategory.DATE_OF_BIRTH}

        # Verify each detection bbox does NOT overlap the field label WordBox ("PAN:", "Aadhaar:", etc.)
        for d in dets:
            page = session.pages[d.page_index]
            label_words = [w for w in page.words if w.text.endswith(":")]
            for lw in label_words:
                assert d.bbox.iou(lw.bbox) < 1e-4


def test_empty_and_malformed_input():
    detector = RuleBasedPIIDetector()
    assert detector.detect(PageData(0, 595.0, 842.0, 1000, 1400, False, "", [])) == []
    assert detector.detect(PageData(0, 595.0, 842.0, 1000, 1400, True, "PAN: ABCDE1234F", [])) == []
    assert is_valid_aadhaar_like("222222222222") is False
