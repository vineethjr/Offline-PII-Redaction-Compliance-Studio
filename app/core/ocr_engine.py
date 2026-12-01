"""Offline OCR engine wrappers with word-level bounding-box normalization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Tuple

from app.config import OCR_CONFIDENCE_THRESHOLD
from app.schemas import NormalizedBBox, WordBox


class BaseOCREngine(ABC):
    """Abstract OCR engine interface for pluggable offline backends."""

    last_low_conf_count: int = 0

    @abstractmethod
    def extract_words(
        self, image_source: Path | bytes, img_width: int, img_height: int
    ) -> Tuple[str, List[WordBox]]:
        """Run OCR on an image (Path or PNG/JPEG bytes) and return (full_text, word_boxes_with_offsets)."""


def _char_weight(ch: str) -> float:
    """Approximate relative glyph width in proportional fonts."""
    if ch in "ilItjfr.,:;|!'\"()[] ":
        return 0.55
    if ch in "mwMW@":
        return 1.35
    return 1.0


def _text_weight(s: str) -> float:
    return sum(_char_weight(c) for c in s)


class RapidOCREngine(BaseOCREngine):
    """Primary offline OCR engine backed by RapidOCR (PP-OCRv4 ONNX Runtime)."""

    def __init__(self, confidence_threshold: float = OCR_CONFIDENCE_THRESHOLD) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.confidence_threshold = confidence_threshold
        self._ocr = RapidOCR()
        self.last_low_conf_count = 0

    def extract_words(
        self, image_source: Path | bytes, img_width: int, img_height: int
    ) -> Tuple[str, List[WordBox]]:
        src = str(image_source) if isinstance(image_source, Path) else image_source
        result, _ = self._ocr(src)
        self.last_low_conf_count = 0
        if not result:
            return "", []

        # Sort OCR lines top-to-bottom, then left-to-right for natural reading order
        parsed_lines = []
        for item in result:
            box_points, text, score = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            if score < self.confidence_threshold:
                self.last_low_conf_count += len(text.split())
                continue
            xs = [pt[0] for pt in box_points]
            ys = [pt[1] for pt in box_points]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            parsed_lines.append((y0, x0, x1, y1, text, score))

        parsed_lines.sort(key=lambda l: (round(l[0] / 12.0), l[1]))

        words: List[WordBox] = []
        text_parts: List[str] = []
        cursor = 0

        for line_idx, (y0, x0, x1, y1, line_text, score) in enumerate(parsed_lines):
            tokens = line_text.split()
            if not tokens:
                continue

            space_w = _char_weight(" ")
            total_weight = sum(_text_weight(t) for t in tokens) + space_w * max(0, len(tokens) - 1)
            line_width = max(1.0, x1 - x0)
            weight_cursor = 0.0

            for tok_idx, token in enumerate(tokens):
                tok_w = _text_weight(token)
                start_ratio = weight_cursor / max(1e-6, total_weight)
                end_ratio = (weight_cursor + tok_w) / max(1e-6, total_weight)
                tok_x0 = x0 + start_ratio * line_width
                tok_x1 = x0 + end_ratio * line_width
                weight_cursor += tok_w + space_w

                if words:
                    sep = "\n" if tok_idx == 0 and line_idx > 0 else " "
                    text_parts.append(sep)
                    cursor += len(sep)

                char_start = cursor
                text_parts.append(token)
                cursor += len(token)
                char_end = cursor

                words.append(
                    WordBox(
                        text=token,
                        bbox=NormalizedBBox.from_pixels(
                            tok_x0, y0, tok_x1, y1, img_width, img_height
                        ),
                        confidence=score,
                        char_start=char_start,
                        char_end=char_end,
                    )
                )

        return "".join(text_parts), words
