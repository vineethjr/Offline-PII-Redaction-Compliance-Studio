"""Deterministic format and checksum validators for rule-based PII detection.

IMPORTANT:
Format matching and checksum validation (e.g. Verhoeff for 12-digit numbers or
PAN structure) are probabilistic heuristics for privacy protection. They do NOT
prove that an identifier belongs to a genuine person or is an authentic government ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
from typing import Iterable, List, Optional, Tuple

# Verhoeff algorithm tables (standard dihedral group D5)
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

# 4th character of Indian PAN indicates holder type
PAN_HOLDER_TYPES = frozenset("PCHFATBLJG")

# OCR confusion maps (applied only when contextualized)
_LETTER_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8"})
_DIGIT_TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B"})


def verhoeff_validate(digits: str) -> bool:
    """Return True if a digit string passes the Verhoeff checksum."""
    if not digits or not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_compute_check_digit(partial_digits: str) -> str:
    """Compute the Verhoeff check digit for a partial numeric string (useful for synthetic test data)."""
    if not partial_digits or not partial_digits.isdigit():
        raise ValueError("partial_digits must be non-empty digits.")
    c = 0
    for i, ch in enumerate(reversed(partial_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def is_valid_aadhaar_like(digits: str) -> bool:
    """Check 12-digit length, non-0/1 start rule, and Verhoeff checksum.

    Note: Passing this check does NOT verify identity or real-world issuance.
    """
    if len(digits) != 12 or not digits.isdigit():
        return False
    if digits[0] in ("0", "1"):
        return False
    # Reject trivial repeated digits like 222222222222
    if len(set(digits)) == 1:
        return False
    return verhoeff_validate(digits)


def is_valid_pan_like(token: str) -> bool:
    """Validate 10-character PAN-like format: [A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]."""
    if len(token) != 10:
        return False
    t = token.upper()
    return (
        t[:3].isalpha()
        and t[3] in PAN_HOLDER_TYPES
        and t[4].isalpha()
        and t[5:9].isdigit()
        and t[9].isalpha()
    )


def normalize_ocr_pan(token: str) -> str:
    """Attempt conservative OCR-confusion repair on a 10-char PAN candidate."""
    cleaned = re.sub(r"[\s\-]", "", token.upper())
    if len(cleaned) != 10:
        return cleaned
    prefix = cleaned[:5].translate(_DIGIT_TO_LETTER)
    middle = cleaned[5:9].translate(_LETTER_TO_DIGIT)
    suffix = cleaned[9].translate(_DIGIT_TO_LETTER)
    return prefix + middle + suffix


def normalize_ocr_aadhaar(token: str) -> str:
    """Attempt conservative OCR-confusion repair on a 12-char Aadhaar candidate."""
    cleaned = re.sub(r"[\s\-]", "", token.upper())
    if len(cleaned) != 12:
        return cleaned
    ext_map = dict(_LETTER_TO_DIGIT)
    ext_map[ord("G")] = "6"
    return cleaned.translate(ext_map)


def is_valid_email_syntax(email: str) -> bool:
    """Practical email syntax check rejecting malformed dots/domains."""
    if not email or "@" not in email:
        return False
    local, _, domain = email.partition("@")
    if not local or not domain or "." not in domain:
        return False
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return False
    if domain.startswith(".") or domain.endswith(".") or ".." in domain:
        return False
    tld = domain.rsplit(".", 1)[-1]
    return len(tld) >= 2 and tld.isalpha()


def is_valid_calendar_date(date_str: str) -> bool:
    """Verify a date string represents a plausible calendar date."""
    s = re.sub(r"\s+", " ", date_str.strip())
    formats = (
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d %b %Y",
        "%d %B %Y",
        "%d-%b-%Y",
    )
    current_year = datetime.now().year
    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            return 1900 <= dt.year <= current_year
        except ValueError:
            continue
    return False


def has_context_keyword(
    full_text: str,
    span_start: int,
    span_end: int,
    keywords: Iterable[str],
    lookback_chars: int = 40,
    lookahead_chars: int = 12,
) -> Optional[str]:
    """Return the matched context keyword if present in the same clause near [span_start, span_end)."""
    raw_before = full_text[max(0, span_start - lookback_chars) : span_start]
    raw_after = full_text[span_end : min(len(full_text), span_end + lookahead_chars)]

    # Prevent context bleeding across line breaks or explicit field separators
    for sep in ("\n", "|", ";"):
        if sep in raw_before:
            raw_before = raw_before.rsplit(sep, 1)[-1]
        if sep in raw_after:
            raw_after = raw_after.split(sep, 1)[0]

    window = (raw_before + " " + raw_after).lower()
    for kw in keywords:
        if re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])", window):
            return kw
    return None


def has_spatial_column_header(
    words: list,
    bbox,
    keywords: Iterable[str],
    max_vertical_gap: float = 0.25,
    x_tolerance: float = 0.05,
) -> Optional[str]:
    """Check if a column header above `bbox` in a 2D table matches any keyword."""
    if not words or bbox is None:
        return None
    kw_set = {k.lower() for k in keywords}
    for w in words:
        if w.bbox.y1 > bbox.y0 or (bbox.y0 - w.bbox.y1) > max_vertical_gap:
            continue
        if w.bbox.x1 < (bbox.x0 - x_tolerance) or w.bbox.x0 > (bbox.x1 + x_tolerance):
            continue
        cleaned = re.sub(r"[:\.\-\s]+$", "", w.text.strip()).lower()
        if cleaned in kw_set:
            return cleaned
    return None


def has_spatial_row_label(
    words: list,
    bbox,
    keywords: Iterable[str],
    y_tolerance: float = 0.025,
    max_x_gap: float = 0.50,
) -> Optional[str]:
    """Check if words to the left of `bbox` on the same horizontal row match any keyword."""
    if not words or bbox is None:
        return None
    det_yc = (bbox.y0 + bbox.y1) / 2.0
    left_words = []
    for w in words:
        w_yc = (w.bbox.y0 + w.bbox.y1) / 2.0
        if abs(w_yc - det_yc) <= y_tolerance and w.bbox.x1 <= (bbox.x0 + 0.02):
            if (bbox.x0 - w.bbox.x1) <= max_x_gap:
                left_words.append((w.bbox.x0, w.text))
    if not left_words:
        return None
    left_words.sort(key=lambda t: t[0])
    row_text = " ".join(t[1] for t in left_words).lower()
    for sep in ("|", ";"):
        if sep in row_text:
            row_text = row_text.rsplit(sep, 1)[-1]
    for kw in keywords:
        if re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])", row_text):
            return kw
    return None


@dataclass
class RuleDetectorConfig:
    """Configurable rules and patterns for organization-specific identifiers."""

    dob_keywords: Tuple[str, ...] = (
        "dob",
        "d.o.b",
        "date of birth",
        "birth date",
        "born",
        "yob",
    )
    aadhaar_keywords: Tuple[str, ...] = (
        "aadhaar",
        "aadhar",
        "uid",
        "uidai",
        "vid",
    )
    pan_keywords: Tuple[str, ...] = (
        "pan",
        "permanent account",
        "income tax",
    )
    bank_keywords: Tuple[str, ...] = (
        "a/c",
        "ac no",
        "acct",
        "account",
        "account no",
        "bank",
        "sb a/c",
        "ifsc",
    )
    # Configurable numeric length range for bank account numbers (default 9-18 digits)
    bank_account_min_digits: int = 9
    bank_account_max_digits: int = 18
    bank_ifsc_pattern: str = r"\b[A-Z]{4}0[A-Z0-9]{6}\b"

    medical_keywords: Tuple[str, ...] = (
        "mrn",
        "uhid",
        "patient id",
        "op no",
        "ip no",
        "case id",
        "hospital id",
        "reg no",
        "medical record",
    )
    # Configurable medical record ID pattern (applied only near medical_keywords)
    medical_id_patterns: Tuple[str, ...] = (
        r"\b(?:MRN|UHID|OP|IP|PID|MED)[\-/]?\d{4,12}(?:[\-/]\d{1,6})?\b",
        r"\b\d{6,12}\b",
    )
    application_id_keywords: Tuple[str, ...] = (
        "application number",
        "application no",
        "application id",
        "roll number",
        "roll no",
        "registration no",
        "registration number",
    )
    ip_keywords: Tuple[str, ...] = (
        "ip address",
        "ip addr",
        "client ip",
        "ip",
    )
    custom_patterns: List[Tuple[str, str]] = field(default_factory=list)
