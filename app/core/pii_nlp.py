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

# Common form headers, government/legal boilerplate, and acronyms that generic NER misclassifies
_NON_PII_WORDS = frozenset(
    {
        "aadhaar", "aadhar", "uid", "uidai", "vid", "pan", "ifsc", "dob", "yob",
        "uhid", "mrn", "kyc", "op", "ip", "email", "mobile", "phone", "address",
        "name", "sample", "fictional", "invoice", "date", "account", "general",
        "category", "scheduled", "caste", "castes", "tribe", "tribes", "backward",
        "classes", "class", "economically", "weaker", "section", "sections",
        "constitution", "clause", "article", "annexure", "government", "india",
        "ministry", "commission", "university", "grants", "examination", "admit",
        "card", "shift", "scribe", "pwd", "pwbd", "application", "subject",
        "certificate", "income", "assets", "reservation", "signature", "seal",
        "designation", "officer", "village", "taluk", "district", "birth",
        "father", "mother", "candidate", "state", "city", "pin", "code", "note",
        "helpline", "website", "official", "nta", "ugc", "net", "oec", "shri",
        "smt", "sri", "rs", "no", "go", "ms", "resident", "minority",
        "educational", "institutions", "citizen", "citizens", "socially",
        "educationally", "advance", "allotment", "exam", "centre",
        "center", "required", "opted", "number", "belongs", "family", "year",
        "financial", "annual", "photograph", "affixed", "below", "means",
        "includes", "excluded", "eligible", "recognised", "recognized",
        "applicant", "director", "exams", "intimation", "allotted",
    }
)

_NAME_CUE_RE = re.compile(
    r"(?:^|\n|\|)[ \t]*"
    r"(?:Candidate(?:[^A-Za-z0-9\s]s)?[ \t]+Name|Father(?:[^A-Za-z0-9\s]s)?[ \t]+Name|Mother(?:[^A-Za-z0-9\s]s)?[ \t]+Name|"
    r"Applicant(?:[^A-Za-z0-9\s]s)?[ \t]+Name|Patient[ \t]+Name|Customer[ \t]+Name|Full[ \t]+Name|"
    r"Name|S/O|D/O|W/O|C/O)"
    r"(?:[ \t]*[:\-][ \t]*|\t+)"
    r"([A-Z][A-Za-z.\']*(?:[ \t]+[A-Z][A-Za-z.\']*){0,3})",
)

_HONORIFIC_PROSE_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Shri|Smt|Sri)\.?\s+([A-Z][A-Za-z.\']+(?:[ \t]+[A-Z][A-Za-z.\']+){1,2})"
)

_ORG_CUE_RE = re.compile(
    r"(?:^|\n|\|)[ \t]*(?:Employer|Organization|Organisation|Company|Hospital)[ \t]*[:\-][ \t]*([^\n\t|]+)",
    re.IGNORECASE,
)

_ADDRESS_CUE_RE = re.compile(
    r"(?:^|\n|\|)[ \t]*(?:Residential[ \t]+Address|Permanent[ \t]+Address|Present[ \t]+Address|Address)"
    r"(?:[ \t]*[:\-][ \t]*|\t+)"
    r"([^\n\t|]+(?:\n(?![ \t]*(?:Name|Candidate|Father|Mother|Phone|Mobile|Email|PAN|Aadhaar|UID|DOB|Date|Account|IFSC|UHID|MRN|Category|Shift|City|State)\b)[^\n\t|]+){0,2})",
    re.IGNORECASE,
)

_PINCODE_LINE_RE = re.compile(
    r"([^\n\t|]*(?:Road|Rd|Street|St|Nagar|Colony|Lane|Flat|House|Plot|Sector|Dist|Taluk|Pin|Pincode)[^\n\t|]*\b[1-9]\d{5}\b[^\n\t|]*)",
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


def _is_non_pii_candidate(text: str, category: PIICategory) -> bool:
    cleaned = re.sub(r"[:\.\-\s]+$", "", text.strip())
    if not cleaned or len(cleaned) < 2:
        return True
    tokens = [re.sub(r"[^a-zA-Z0-9']", "", t).lower() for t in cleaned.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return True

    if category == PIICategory.PERSON_NAME:
        # Reject if it contains digits, slashes, or any boilerplate/form word
        if any(ch.isdigit() or ch in "/()*" for ch in cleaned):
            return True
        if any(t in _NON_PII_WORDS for t in tokens):
            return True
        if not any(len(t) >= 2 and t.isalpha() for t in tokens):
            return True
        return False

    return all(t in _NON_PII_WORDS for t in tokens)


def _overlaps_any(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


class NLPPiiDetector:
    """Offline NLP detector combining spaCy NER with Indian name/address heuristics.

    By default, unconstrained spaCy ORG and standalone GPE/LOC/FAC predictions are
    disabled because small English NER models frequently misclassify Indian form
    headers, government bodies, and legal boilerplate as ORG/GPE. Explicit
    organization cues (e.g. 'Employer: ...') remain active.
    """

    def __init__(
        self,
        nlp: Optional[Language] = None,
        detect_orgs: bool = False,
        detect_standalone_gpe: bool = False,
    ) -> None:
        self._nlp = nlp if nlp is not None else load_offline_spacy_model()
        self.detect_orgs = detect_orgs
        self.detect_standalone_gpe = detect_standalone_gpe

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        """Run NLP-based detection across all pages."""
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        """Detect PERSON_NAME, contextual ORGANIZATION, and ADDRESS on a single PageData."""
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
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end or _overlaps_any(start, end, claimed_spans):
                return
            snippet = text[start:end]
            if _is_non_pii_candidate(snippet, category):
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

        # 1. Contextual multi-line Address Cue Extraction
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

        # 3. Contextual Name Cue Extraction (supports ':' and 2-column table '\t')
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

        # 3c. 2D Spatial Row Name Fallback (handles table cells with slight y-offset or split apostrophes)
        _ROW_NAME_LABELS = (
            "candidate's name", "candidate’s name", "father's name", "father’s name",
            "mother's name", "mother’s name", "applicant's name", "applicant’s name",
            "applicant name", "patient name", "customer name", "full name",
            "candidate name", "father name", "mother name",
        )
        for i in range(len(page.words) - 1):
            w0 = page.words[i]
            w1 = page.words[i + 1]
            norm_first = re.sub(r"[^a-z]s$", "'s", w0.text.lower())
            candidates = [(f"{norm_first} {w1.text.lower()}".rstrip(":-"), w1)]
            if i + 2 < len(page.words) and re.fullmatch(r"[^a-z0-9]?s", w1.text.lower()):
                w2 = page.words[i + 2]
                candidates.append((f"{w0.text.lower()} {w2.text.lower()}".rstrip(":-"), w2))

            for pair, last_lbl_w in candidates:
                if pair in _ROW_NAME_LABELS:
                    lbl_yc = (w0.bbox.y0 + w0.bbox.y1) / 2.0
                    lbl_x1 = last_lbl_w.bbox.x1
                    right_words = [
                        rw for rw in page.words
                        if abs(((rw.bbox.y0 + rw.bbox.y1) / 2.0) - lbl_yc) <= 0.018
                        and rw.bbox.x0 > lbl_x1 + 0.01
                        and rw.bbox.x0 < lbl_x1 + 0.45
                    ]
                    if right_words:
                        right_words.sort(key=lambda rw: rw.char_start)
                        add_detection(
                            right_words[0].char_start,
                            right_words[-1].char_end,
                            PIICategory.PERSON_NAME,
                            0.89,
                            DetectionMethod.HYBRID_CONTEXT,
                            f"2D table row name label '{pair}'",
                        )
                    break

        # 3c. Explicit Organization field cues
        for m in _ORG_CUE_RE.finditer(text):
            start, end = m.span(1)
            add_detection(
                start,
                end,
                PIICategory.ORGANIZATION,
                0.86,
                DetectionMethod.HYBRID_CONTEXT,
                "Explicit organization field cue",
            )

        # 4. Offline spaCy NER (strictly filtered to prevent form boilerplate false positives)
        doc = self._nlp(text)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                if len(ent.text.strip().split()) < 2 and len(ent.text.strip()) < 4:
                    continue
                add_detection(
                    ent.start_char,
                    ent.end_char,
                    PIICategory.PERSON_NAME,
                    0.83,
                    DetectionMethod.NLP_NER,
                    "Offline spaCy NER (PERSON)",
                )
            elif ent.label_ == "ORG" and self.detect_orgs:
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
            elif ent.label_ in ("GPE", "LOC", "FAC") and self.detect_standalone_gpe:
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
