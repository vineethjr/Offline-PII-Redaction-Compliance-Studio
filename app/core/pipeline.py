"""Unified multi-modal PII detection pipeline (Rules + NLP + CV Face & QR)."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from app.core.cv_face import FaceDetectorCV, QRCodeDetectorCV, SignatureRegionDetector
from app.core.pii_hybrid import HybridPIIDetector
from app.schemas import DetectionItem, PageData


class MultiModalPIIPipeline:
    """Orchestrates Rule-Based, Offline NLP, Face CV, QR Code, and Signature detectors."""

    def __init__(
        self,
        text_detector: Optional[HybridPIIDetector] = None,
        face_detector: Optional[FaceDetectorCV] = None,
        qr_detector: Optional[QRCodeDetectorCV] = None,
        signature_detector: Optional[SignatureRegionDetector] = None,
    ) -> None:
        self.text_detector = text_detector or HybridPIIDetector()
        self.face_detector = face_detector or FaceDetectorCV()
        self.qr_detector = qr_detector or QRCodeDetectorCV()
        self.signature_detector = signature_detector or SignatureRegionDetector()

    def run(self, pages: List[PageData]) -> Tuple[List[DetectionItem], float]:
        """Run all offline detectors across pages and return (detections, elapsed_sec)."""
        t0 = time.perf_counter()
        text_items = self.text_detector.detect_pages(pages)
        face_items = self.face_detector.detect_pages(pages)
        qr_items = self.qr_detector.detect_pages(pages)
        sig_items = self.signature_detector.detect_pages(pages, face_items + qr_items)

        all_items = text_items + face_items + qr_items + sig_items
        all_items.sort(
            key=lambda d: (
                d.page_index,
                d.char_start if d.char_start is not None else 10**9,
                d.bbox.y0,
                d.bbox.x0,
            )
        )
        elapsed = time.perf_counter() - t0
        return all_items, elapsed
