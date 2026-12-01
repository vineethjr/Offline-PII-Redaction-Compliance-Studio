"""Unit tests for Phase 1 shared schemas and coordinate conversions."""

import pytest

from app.schemas import (
    AuditRecord,
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    ReviewStatus,
    mask_pii_preview,
)


def test_normalized_bbox_clamping_and_ordering():
    box = NormalizedBBox(-0.2, 0.8, 1.5, 0.2)
    assert box.x0 == 0.0
    assert box.y0 == 0.2
    assert box.x1 == 1.0
    assert box.y1 == 0.8


def test_pixel_and_pdf_round_trip():
    img_w, img_h = 1000, 2000
    box = NormalizedBBox.from_pixels(100, 400, 500, 1000, img_w, img_h)
    assert box.to_pixels(img_w, img_h) == (100, 400, 500, 1000)

    pt_w, pt_h = 595.0, 842.0
    pts = box.to_pdf_points(pt_w, pt_h)
    back = NormalizedBBox.from_pdf_points(*pts, pt_w, pt_h)
    assert pytest.approx(back.x0, abs=1e-6) == box.x0
    assert pytest.approx(back.y1, abs=1e-6) == box.y1


def test_bbox_iou_and_merge():
    a = NormalizedBBox(0.0, 0.0, 0.5, 0.5)
    b = NormalizedBBox(0.25, 0.25, 0.75, 0.75)
    # Intersection = 0.25*0.25 = 0.0625; Union = 0.25 + 0.25 - 0.0625 = 0.4375
    assert pytest.approx(a.iou(b), abs=1e-6) == 0.0625 / 0.4375

    merged = a.merge(b)
    assert merged == NormalizedBBox(0.0, 0.0, 0.75, 0.75)


def test_detection_item_masks_preview_by_default():
    item = DetectionItem(
        page_index=0,
        category=PIICategory.AADHAAR_LIKE,
        bbox=NormalizedBBox(0.1, 0.1, 0.3, 0.15),
        confidence=0.95,
        method=DetectionMethod.REGEX_VALIDATOR,
        raw_text="234567891234",
        rationale="12-digit match + Verhoeff checksum",
    )
    assert item.status == ReviewStatus.PENDING
    assert item.preview_text != item.raw_text
    assert item.preview_text.startswith("23") and item.preview_text.endswith("34")
    assert mask_pii_preview("", PIICategory.FACE) == "[HUMAN FACE]"


def test_audit_record_has_no_raw_pii_fields():
    rec = AuditRecord(
        document_id="doc-001",
        document_sha256="abc123",
        page_count=2,
        detected_count=5,
        approved_count=4,
        rejected_count=1,
        categories_detected={"AADHAAR_LIKE": 1, "PERSON_NAME": 3, "FACE": 1},
        processing_duration_sec=1.42,
        export_status="SUCCESS",
        leakage_check_passed=True,
    )
    assert rec.leakage_check_passed is True
    assert not hasattr(rec, "raw_text")
