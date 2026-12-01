"""Shared data contracts for OCR, NLP/PII detection, CV, Redaction, UI, and Audit Logging.

All spatial coordinates use a canonical normalized [0.0, 1.0] coordinate system
relative to page width and height. This guarantees exact alignment across:
- Native PDF point coordinates (72 DPI)
- Rendered OCR/CV pixel coordinates (e.g., 200-300 DPI)
- PySide6 QGraphicsView zoom/pan overlays
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple
import uuid


class PIICategory(str, Enum):
    """Supported PII and visual sensitivity categories."""

    PERSON_NAME = "PERSON_NAME"
    ADDRESS = "ADDRESS"
    PHONE_NUMBER = "PHONE_NUMBER"
    EMAIL = "EMAIL"
    AADHAAR_LIKE = "AADHAAR_LIKE"
    PAN_LIKE = "PAN_LIKE"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    MEDICAL_ID = "MEDICAL_ID"
    APPLICATION_ID = "APPLICATION_ID"
    IP_ADDRESS = "IP_ADDRESS"
    ORGANIZATION = "ORGANIZATION"
    FACE = "FACE"
    QR_CODE = "QR_CODE"
    SIGNATURE = "SIGNATURE"
    MANUAL_CUSTOM = "MANUAL_CUSTOM"


class DetectionMethod(str, Enum):
    """Provenance of how a detection was produced."""

    REGEX_VALIDATOR = "REGEX_VALIDATOR"
    NLP_NER = "NLP_NER"
    HYBRID_CONTEXT = "HYBRID_CONTEXT"
    CV_FACE = "CV_FACE"
    CV_QR = "CV_QR"
    CV_SIGNATURE = "CV_SIGNATURE"
    MANUAL = "MANUAL"


class ReviewStatus(str, Enum):
    """Human-in-the-loop verification state."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EDITED = "EDITED"


def mask_pii_preview(raw_text: str, category: PIICategory) -> str:
    """Return a privacy-safe masked preview string for UI display/export summaries."""
    if category == PIICategory.FACE:
        return "[HUMAN FACE]"
    if category == PIICategory.QR_CODE:
        return "[QR CODE]"
    if category == PIICategory.SIGNATURE:
        return "[SIGNATURE]"
    if category == PIICategory.MANUAL_CUSTOM:
        return "[MANUAL REGION]"
    cleaned = raw_text.strip()
    if not cleaned:
        return "[EMPTY]"
    if len(cleaned) <= 4:
        return "*" * len(cleaned)
    if len(cleaned) <= 8:
        return cleaned[0] + ("*" * (len(cleaned) - 2)) + cleaned[-1]
    return f"{cleaned[:2]}{'*' * min(8, len(cleaned) - 4)}{cleaned[-2:]}"


@dataclass(frozen=True)
class NormalizedBBox:
    """Axis-aligned bounding box in normalized [0.0, 1.0] page coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        cx0 = max(0.0, min(1.0, float(self.x0)))
        cy0 = max(0.0, min(1.0, float(self.y0)))
        cx1 = max(0.0, min(1.0, float(self.x1)))
        cy1 = max(0.0, min(1.0, float(self.y1)))
        if cx1 < cx0:
            cx0, cx1 = cx1, cx0
        if cy1 < cy0:
            cy0, cy1 = cy1, cy0
        object.__setattr__(self, "x0", cx0)
        object.__setattr__(self, "y0", cy0)
        object.__setattr__(self, "x1", cx1)
        object.__setattr__(self, "y1", cy1)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @classmethod
    def from_pixels(
        cls, x0: float, y0: float, x1: float, y1: float, img_width: int, img_height: int
    ) -> "NormalizedBBox":
        if img_width <= 0 or img_height <= 0:
            raise ValueError("Image dimensions must be positive.")
        return cls(x0 / img_width, y0 / img_height, x1 / img_width, y1 / img_height)

    @classmethod
    def from_pdf_points(
        cls, x0: float, y0: float, x1: float, y1: float, page_width_pt: float, page_height_pt: float
    ) -> "NormalizedBBox":
        if page_width_pt <= 0 or page_height_pt <= 0:
            raise ValueError("PDF page dimensions must be positive.")
        return cls(x0 / page_width_pt, y0 / page_height_pt, x1 / page_width_pt, y1 / page_height_pt)

    def to_pixels(self, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        return (
            int(round(self.x0 * img_width)),
            int(round(self.y0 * img_height)),
            int(round(self.x1 * img_width)),
            int(round(self.y1 * img_height)),
        )

    def to_pdf_points(self, page_width_pt: float, page_height_pt: float) -> Tuple[float, float, float, float]:
        return (
            self.x0 * page_width_pt,
            self.y0 * page_height_pt,
            self.x1 * page_width_pt,
            self.y1 * page_height_pt,
        )

    def iou(self, other: "NormalizedBBox") -> float:
        """Compute Intersection over Union with another NormalizedBBox."""
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        inter_w = max(0.0, ix1 - ix0)
        inter_h = max(0.0, iy1 - iy0)
        inter_area = inter_w * inter_h
        union_area = self.area + other.area - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    def merge(self, other: "NormalizedBBox") -> "NormalizedBBox":
        """Return the minimal enclosing bounding box of self and other."""
        return NormalizedBBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )


@dataclass
class WordBox:
    """Single word extracted from native PDF text or offline OCR."""

    text: str
    bbox: NormalizedBBox
    confidence: float = 1.0
    char_start: int = 0
    char_end: int = 0


@dataclass
class PageData:
    """Normalized representation of a single document page."""

    page_index: int
    width_pt: float
    height_pt: float
    width_px: int
    height_px: int
    is_scanned: bool
    full_text: str = ""
    words: List[WordBox] = field(default_factory=list)
    image_path: Optional[str] = None
    image_bytes: Optional[bytes] = field(default=None, repr=False)
    mean_ocr_confidence: float = 1.0
    low_conf_word_count: int = 0
    embedded_image_boxes: List[NormalizedBBox] = field(default_factory=list)


@dataclass
class DetectionItem:
    """A single detected PII or visual region awaiting human review."""

    page_index: int
    category: PIICategory
    bbox: NormalizedBBox
    confidence: float
    method: DetectionMethod
    raw_text: str = ""
    preview_text: str = ""
    rationale: str = ""
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    status: ReviewStatus = ReviewStatus.PENDING
    detection_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        if not self.preview_text:
            self.preview_text = mask_pii_preview(self.raw_text, self.category)


@dataclass
class AuditRecord:
    """Privacy-safe audit log entry. NEVER stores raw PII or original file contents."""

    document_id: str
    document_sha256: str
    page_count: int
    detected_count: int
    approved_count: int
    rejected_count: int
    categories_detected: Dict[str, int]
    processing_duration_sec: float
    export_status: str
    leakage_check_passed: bool
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
