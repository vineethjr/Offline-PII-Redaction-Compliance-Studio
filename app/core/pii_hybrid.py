"""Hybrid PII detection pipeline combining deterministic rules and offline NLP."""

from __future__ import annotations

from typing import List, Optional

from app.core.pii_nlp import NLPPiiDetector
from app.core.pii_regex import RuleBasedPIIDetector
from app.schemas import DetectionItem, PageData


def _spans_overlap(a: DetectionItem, b: DetectionItem) -> bool:
    if (
        a.char_start is not None
        and a.char_end is not None
        and b.char_start is not None
        and b.char_end is not None
    ):
        return a.char_start < b.char_end and a.char_end > b.char_start
    return a.bbox.iou(b.bbox) > 0.25


class HybridPIIDetector:
    """Combines RuleBasedPIIDetector (high-precision patterns) with NLPPiiDetector."""

    def __init__(
        self,
        rule_detector: Optional[RuleBasedPIIDetector] = None,
        nlp_detector: Optional[NLPPiiDetector] = None,
    ) -> None:
        self.rule_detector = rule_detector or RuleBasedPIIDetector()
        self.nlp_detector = nlp_detector or NLPPiiDetector()

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        """Run hybrid detection across all pages."""
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        """Run rule-based and NLP detectors, giving priority to deterministic rule matches."""
        rule_items = self.rule_detector.detect(page)
        nlp_items = self.nlp_detector.detect(page)

        merged: List[DetectionItem] = list(rule_items)
        for nlp_item in nlp_items:
            if any(_spans_overlap(nlp_item, existing) for existing in merged):
                continue
            merged.append(nlp_item)

        merged.sort(key=lambda d: (d.char_start if d.char_start is not None else 0))
        return merged
