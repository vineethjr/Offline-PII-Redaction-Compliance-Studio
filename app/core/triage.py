"""Dual-layer confidence triage for prioritizing human-in-the-loop review."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.schemas import DetectionItem, PageData


@dataclass
class PageTriageReport:
    """Risk and confidence summary for a single page."""

    page_index: int
    risk_level: str  # "LOW", "MEDIUM", "HIGH"
    mean_ocr_confidence: float
    low_conf_word_count: int
    low_conf_detection_count: int
    reason: str


def compute_page_triage(
    page: PageData,
    detections: List[DetectionItem],
    det_threshold: float = 0.85,
) -> PageTriageReport:
    """Assess whether a page needs priority manual inspection due to low OCR/model confidence."""
    page_dets = [d for d in detections if d.page_index == page.page_index]
    low_dets = sum(1 for d in page_dets if d.confidence < det_threshold)

    reasons: List[str] = []
    if page.is_scanned and page.mean_ocr_confidence < 0.80:
        reasons.append(f"Low OCR confidence ({page.mean_ocr_confidence:.0%})")
    if page.low_conf_word_count > 0:
        reasons.append(f"{page.low_conf_word_count} low-conf OCR token(s) dropped")
    if low_dets > 0:
        reasons.append(f"{low_dets} uncertain detection(s) <{det_threshold:.0%}")
    if page.is_scanned and not page_dets:
        reasons.append("Scanned page with 0 auto-detections (check for handwriting/missed PII)")

    if len(reasons) >= 2 or (page.is_scanned and page.mean_ocr_confidence < 0.70):
        risk = "HIGH"
    elif reasons:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return PageTriageReport(
        page_index=page.page_index,
        risk_level=risk,
        mean_ocr_confidence=page.mean_ocr_confidence,
        low_conf_word_count=page.low_conf_word_count,
        low_conf_detection_count=low_dets,
        reason="; ".join(reasons) if reasons else "High OCR & detection confidence",
    )
