"""Modular, deterministic rule-based and checksum-validated PII detector (Phase 4)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from app.core.span_mapper import map_span_to_bbox
from app.core.validators import (
    RuleDetectorConfig,
    has_context_keyword,
    has_spatial_column_header,
    has_spatial_row_label,
    is_valid_aadhaar_like,
    is_valid_calendar_date,
    is_valid_email_syntax,
    is_valid_pan_like,
    normalize_ocr_aadhaar,
    normalize_ocr_pan,
)
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    PIICategory,
    PageData,
    ReviewStatus,
)

# Precompiled deterministic patterns
_AADHAAR_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4})(?!\d)")
_AADHAAR_OCR_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9]{4}[\s\-]?[A-Za-z0-9]{4}[\s\-]?[A-Za-z0-9]{4})(?![A-Za-z0-9])"
)
_PAN_STRICT_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{5}\d{4}[A-Za-z])(?![A-Za-z0-9])")
_PAN_OCR_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9]{5}[\s\-]?[A-Za-z0-9]{4}[\s\-]?[A-Za-z0-9])(?![A-Za-z0-9])"
)
_PHONE_RE = re.compile(
    r"(?<!\d)((?:(?:\+91|91|0)[\s\-]?)?[6-9]\d{2}[\s\-]?\d{2,3}[\s\-]?\d{4,5})(?!\d)"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})(?![A-Za-z0-9._%+\-])"
)
_APP_ID_RE = re.compile(r"(?<![A-Za-z0-9])(\d{8,18}|[A-Z]{2,5}[\-/]?\d{6,14})(?![A-Za-z0-9])")
_IP_RE = re.compile(
    r"(?<![\d.])((?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?))(?![\d.])"
)
_DATE_RE = re.compile(
    r"\b("
    r"\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{4}"
    r"|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}"
    r"|\d{1,2}[\s\-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[\s\-]\d{4}"
    r")\b",
    re.IGNORECASE,
)


def _overlaps_any(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


class RuleBasedPIIDetector:
    """Deterministic rule-based PII detector with checksum and context validation."""

    def __init__(self, config: Optional[RuleDetectorConfig] = None) -> None:
        self.config = config or RuleDetectorConfig()
        self._bank_num_re = re.compile(
            rf"(?<!\d)(\d{{{self.config.bank_account_min_digits},{self.config.bank_account_max_digits}}})(?!\d)"
        )
        self._ifsc_re = re.compile(self.config.bank_ifsc_pattern)
        self._medical_res = [re.compile(p, re.IGNORECASE) for p in self.config.medical_id_patterns]

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        """Run rule-based detection across all pages in a document."""
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        """Run all rule-based detectors on a single PageData."""
        text = page.full_text
        if not text or not page.words:
            return []

        detections: List[DetectionItem] = []
        claimed_spans: List[Tuple[int, int]] = []

        def add_detection(
            start: int,
            end: int,
            category: PIICategory,
            confidence: float,
            method: DetectionMethod,
            rationale: str,
        ) -> None:
            if _overlaps_any(start, end, claimed_spans):
                return
            bbox = map_span_to_bbox(page, start, end)
            if bbox is None:
                return
            claimed_spans.append((start, end))
            detections.append(
                DetectionItem(
                    page_index=page.page_index,
                    category=category,
                    bbox=bbox,
                    confidence=confidence,
                    method=method,
                    raw_text=text[start:end],
                    rationale=rationale,
                    char_start=start,
                    char_end=end,
                    status=ReviewStatus.PENDING,
                )
            )

        # 1. Aadhaar-like 12-digit numbers with Verhoeff checksum
        for m in _AADHAAR_RE.finditer(text):
            start, end = m.span(1)
            digits = re.sub(r"[\s\-]", "", m.group(1))
            if not is_valid_aadhaar_like(digits):
                continue
            ctx = has_context_keyword(text, start, end, self.config.aadhaar_keywords)
            conf = 0.96 if ctx else 0.86
            method = DetectionMethod.HYBRID_CONTEXT if ctx else DetectionMethod.REGEX_VALIDATOR
            rationale = (
                "12-digit Aadhaar-like pattern + Verhoeff checksum"
                + (f" + context '{ctx}'" if ctx else "")
                + " (format check only, not identity proof)"
            )
            add_detection(start, end, PIICategory.AADHAAR_LIKE, conf, method, rationale)

        for m in _AADHAAR_OCR_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            ctx = has_context_keyword(text, start, end, self.config.aadhaar_keywords)
            if not ctx:
                continue
            repaired = normalize_ocr_aadhaar(m.group(1))
            if is_valid_aadhaar_like(repaired):
                add_detection(
                    start,
                    end,
                    PIICategory.AADHAAR_LIKE,
                    0.85,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"OCR-normalized Aadhaar-like pattern + Verhoeff checksum + context '{ctx}' (format check only)",
                )

        # 2. PAN-like 10-character identifiers (strict + contextual OCR-repair)
        for m in _PAN_STRICT_RE.finditer(text):
            start, end = m.span(1)
            if is_valid_pan_like(m.group(1)):
                ctx = has_context_keyword(text, start, end, self.config.pan_keywords)
                conf = 0.96 if ctx else 0.88
                method = DetectionMethod.HYBRID_CONTEXT if ctx else DetectionMethod.REGEX_VALIDATOR
                rationale = "10-character PAN-like format" + (f" + context '{ctx}'" if ctx else "")
                add_detection(start, end, PIICategory.PAN_LIKE, conf, method, rationale)

        for m in _PAN_OCR_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            ctx = has_context_keyword(text, start, end, self.config.pan_keywords)
            if not ctx:
                continue
            repaired = normalize_ocr_pan(m.group(1))
            if is_valid_pan_like(repaired):
                add_detection(
                    start,
                    end,
                    PIICategory.PAN_LIKE,
                    0.85,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"OCR-normalized PAN-like format + context '{ctx}'",
                )

        # 3. Configurable Bank Account Numbers & IFSC
        for m in self._ifsc_re.finditer(text):
            start, end = m.span(0)
            ctx = has_context_keyword(text, start, end, self.config.bank_keywords)
            conf = 0.92 if ctx else 0.82
            add_detection(
                start,
                end,
                PIICategory.BANK_ACCOUNT,
                conf,
                DetectionMethod.HYBRID_CONTEXT if ctx else DetectionMethod.REGEX_VALIDATOR,
                "IFSC-like bank branch code" + (f" + context '{ctx}'" if ctx else ""),
            )

        for m in self._bank_num_re.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            ctx = has_context_keyword(text, start, end, self.config.bank_keywords)
            if not ctx:
                cand_bbox = map_span_to_bbox(page, start, end)
                ctx = has_spatial_column_header(page.words, cand_bbox, self.config.bank_keywords)
            if ctx:
                add_detection(
                    start,
                    end,
                    PIICategory.BANK_ACCOUNT,
                    0.88,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"Configurable {self.config.bank_account_min_digits}-{self.config.bank_account_max_digits} digit number + bank context '{ctx}'",
                )

        # 4. Configurable Medical Record Identifiers (context-gated)
        for med_re in self._medical_res:
            for m in med_re.finditer(text):
                start, end = m.span(0)
                if _overlaps_any(start, end, claimed_spans):
                    continue
                ctx = has_context_keyword(text, start, end, self.config.medical_keywords)
                if ctx:
                    add_detection(
                        start,
                        end,
                        PIICategory.MEDICAL_ID,
                        0.87,
                        DetectionMethod.HYBRID_CONTEXT,
                        f"Configurable medical ID pattern + context '{ctx}'",
                    )

        # 5. Indian Mobile Phone Numbers
        for m in _PHONE_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            digits_only = re.sub(r"\D", "", m.group(1))
            if digits_only.startswith("91") and len(digits_only) == 12:
                core_10 = digits_only[2:]
            elif digits_only.startswith("0") and len(digits_only) == 11:
                core_10 = digits_only[1:]
            else:
                core_10 = digits_only
            if len(core_10) != 10 or core_10[0] not in "6789":
                continue
            add_detection(
                start,
                end,
                PIICategory.PHONE_NUMBER,
                0.92,
                DetectionMethod.REGEX_VALIDATOR,
                "Indian 10-digit mobile number pattern",
            )

        # 6. Email Addresses
        for m in _EMAIL_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            if is_valid_email_syntax(m.group(1)):
                add_detection(
                    start,
                    end,
                    PIICategory.EMAIL,
                    0.95,
                    DetectionMethod.REGEX_VALIDATOR,
                    "Valid email syntax",
                )

        # 7. Contextual Dates of Birth (clause context OR 2D row label OR 2D column header)
        for m in _DATE_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            if not is_valid_calendar_date(m.group(1)):
                continue
            ctx = has_context_keyword(text, start, end, self.config.dob_keywords)
            if not ctx:
                cand_bbox = map_span_to_bbox(page, start, end)
                ctx = has_spatial_row_label(page.words, cand_bbox, self.config.dob_keywords) or has_spatial_column_header(page.words, cand_bbox, self.config.dob_keywords)
            if ctx:
                add_detection(
                    start,
                    end,
                    PIICategory.DATE_OF_BIRTH,
                    0.91,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"Valid calendar date + DOB context '{ctx}'",
                )

        # 8. Contextual Application / Roll / Registration Numbers
        for m in _APP_ID_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            ctx = has_context_keyword(text, start, end, self.config.application_id_keywords)
            if not ctx:
                cand_bbox = map_span_to_bbox(page, start, end)
                ctx = has_spatial_row_label(page.words, cand_bbox, self.config.application_id_keywords)
            if ctx:
                add_detection(
                    start,
                    end,
                    PIICategory.APPLICATION_ID,
                    0.88,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"Application/Roll ID + context '{ctx}'",
                )

        # 9. Contextual IP Addresses
        for m in _IP_RE.finditer(text):
            start, end = m.span(1)
            if _overlaps_any(start, end, claimed_spans):
                continue
            ctx = has_context_keyword(text, start, end, self.config.ip_keywords)
            if ctx:
                add_detection(
                    start,
                    end,
                    PIICategory.IP_ADDRESS,
                    0.90,
                    DetectionMethod.HYBRID_CONTEXT,
                    f"IPv4 address + context '{ctx}'",
                )

        detections.sort(key=lambda d: (d.char_start if d.char_start is not None else 0))
        return detections
