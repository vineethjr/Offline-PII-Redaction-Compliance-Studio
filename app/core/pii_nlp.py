"""Offline NLP-based PII detector using local spaCy NER + Indian context heuristics."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import spacy
from spacy.language import Language

from app.config import SPACY_LOCAL_DIR, SPACY_MODEL_NAME
from app.core.span_mapper import map_span_to_bbox
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    PIICategory,
    PageData,
    ReviewStatus,
)

# Common form headers/acronyms that generic NER models often misclassify as ORG/PERSON
_FORM_LABEL_STOPWORDS = frozenset(
    {
        "aadhaar",
        "aadhar",
        "uid",
        "uidai",
        "vid",
        "pan",
        "ifsc",
        "dob",
        "yob",
        "uhid",
        "mrn",
        "kyc",
        "op",
        "ip",
        "email",
        "mobile",
        "phone",
        "address",
        "name",
        "sample",
        "fictional",
        "invoice",
        "date",
        "account",
    }
)

_NAME_CUE_RE = re.compile(
    r"(?:^|\n|\|)[ \t]*(?:Applicant[ \t]+Name|Patient[ \t]+Name|Customer[ \t]+Name|Full[ \t]+Name|Name|S/O|D/O|W/O|C/O)[ \t]*[:\-][ \t]*"
    r"([A-Z][A-Za-z.\']+(?:[ \t]+[A-Z][A-Za-z.\']+){0,3})",
)

_HONORIFIC_PROSE_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Shri|Smt|Sri)\.?\s+([A-Z][A-Za-z\']+(?:[ \t]+[A-Z][A-Za-z\']+){1,2})"
)

_ADDRESS_CUE_RE = re.compile(
    r"(?:^|\n|\|)\s*(?:Residential\s+Address|Permanent\s+Address|Present\s+Address|Address)\s*[:\-]\s*"
    r"([^\n|]+(?:\n(?!\s*(?:Name|Phone|Mobile|Email|PAN|Aadhaar|UID|DOB|Date|Account|IFSC|UHID|MRN)\s*[:\-])[^\n|]+){0,2})",
    re.IGNORECASE,
)

_PINCODE_LINE_RE = re.compile(
    r"([^\n|]*(?:Road|Rd|Street|St|Nagar|Colony|Lane|Flat|House|Plot|Sector|Dist|Taluk|Pin|Pincode)[^\n|]*\b[1-9]\d{5}\b[^\n|]*)",
    re.IGNORECASE,
)


def load_offline_spacy_model() -> Language:
    """Load the cached spaCy NER pipeline strictly from local storage."""
    if SPACY_LOCAL_DIR.is_dir():
        return spacy.load(str(SPACY_LOCAL_DIR))
    if spacy.util.is_package(SPACY_MODEL_NAME):
        return spacy.load(SPACY_MODEL_NAME)
    raise FileNotFoundError(
        f"Offline spaCy model '{SPACY_MODEL_NAME}' not found. "
        "Run scripts/download_models.py while online first."
    )


def _is_stopword_label(text: str) -> bool:
    cleaned = re.sub(r"[:\.\-\s]+$", "", text.strip()).lower()
    if not cleaned or len(cleaned) < 2:
        return True
    tokens = cleaned.split()
    return all(t in _FORM_LABEL_STOPWORDS for t in tokens)


def _overlaps_any(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


class NLPPiiDetector:
    """Offline NLP detector combining spaCy NER with Indian name/address heuristics."""

    def __init__(self, nlp: Optional[Language] = None) -> None:
        self._nlp = nlp if nlp is not None else load_offline_spacy_model()

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        """Run NLP-based detection across all pages."""
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        """Detect PERSON_NAME, ORGANIZATION, and ADDRESS on a single PageData."""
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
            # Trim leading/trailing whitespace from matched span
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end or _overlaps_any(start, end, claimed_spans):
                return
            snippet = text[start:end]
            if _is_stopword_label(snippet):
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
                    raw_text=snippet,
                    rationale=rationale,
                    char_start=start,
                    char_end=end,
                    status=ReviewStatus.PENDING,
                )
            )

        # 1. Contextual multi-line Address Cue Extraction (highest priority for addresses)
        for m in _ADDRESS_CUE_RE.finditer(text):
            start, end = m.span(1)
            add_detection(
                start,
                end,
                PIICategory.ADDRESS,
                0.89,
                DetectionMethod.HYBRID_CONTEXT,
                "Address field cue + multi-line layout grouping",
            )

        # 2. Standalone Indian PIN-code address line heuristic
        for m in _PINCODE_LINE_RE.finditer(text):
            start, end = m.span(1)
            add_detection(
                start,
                end,
                PIICategory.ADDRESS,
                0.82,
                DetectionMethod.HYBRID_CONTEXT,
                "Indian 6-digit PIN code + address keyword heuristic",
            )

        # 3. Contextual Name Cue Extraction (catches Indian names missed by generic NER)
        for m in _NAME_CUE_RE.finditer(text):
            start, end = m.span(1)
            add_detection(
                start,
                end,
                PIICategory.PERSON_NAME,
                0.90,
                DetectionMethod.HYBRID_CONTEXT,
                "Person name field cue + capitalized name pattern",
            )

        # 3b. Indian Honorifics in unstructured prose (e.g. 'Shri Vijayan Nair')
        for m in _HONORIFIC_PROSE_RE.finditer(text):
            start, end = m.span(1)
            add_detection(
                start,
                end,
                PIICategory.PERSON_NAME,
                0.86,
                DetectionMethod.HYBRID_CONTEXT,
                "Honorific cue + capitalized Indian prose name",
            )

        # 4. Offline spaCy NER (PERSON, ORG, GPE/LOC/FAC)
        doc = self._nlp(text)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                add_detection(
                    ent.start_char,
                    ent.end_char,
                    PIICategory.PERSON_NAME,
                    0.83,
                    DetectionMethod.NLP_NER,
                    "Offline spaCy NER (PERSON)",
                )
            elif ent.label_ == "ORG":
                # Skip short all-caps tokens (often form field codes like PAN/IFSC/UHID)
                if ent.text.isupper() and len(ent.text) <= 6:
                    continue
                add_detection(
                    ent.start_char,
                    ent.end_char,
                    PIICategory.ORGANIZATION,
                    0.78,
                    DetectionMethod.NLP_NER,
                    "Offline spaCy NER (ORG)",
                )
            elif ent.label_ in ("GPE", "LOC", "FAC"):
                add_detection(
                    ent.start_char,
                    ent.end_char,
                    PIICategory.ADDRESS,
                    0.72,
                    DetectionMethod.NLP_NER,
                    f"Offline spaCy NER ({ent.label_})",
                )

        detections.sort(key=lambda d: (d.char_start if d.char_start is not None else 0))
        return detections
