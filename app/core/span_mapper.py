"""Maps character-offset spans in PageData.full_text to tight NormalizedBBox regions."""

from __future__ import annotations

from typing import List, Optional

from app.schemas import NormalizedBBox, PageData, WordBox


def _clip_word_bbox(word: WordBox, span_start: int, span_end: int) -> NormalizedBBox:
    """Proportionally slice a WordBox horizontally when only part of the token matched.

    This prevents over-redacting adjacent labels (e.g. 'DOB:12/05/1995') or
    trailing punctuation (e.g. '9876543210,').
    """
    word_len = max(1, word.char_end - word.char_start)
    ov_start = max(word.char_start, span_start)
    ov_end = min(word.char_end, span_end)

    if ov_start == word.char_start and ov_end == word.char_end:
        return word.bbox

    left_ratio = (ov_start - word.char_start) / word_len
    right_ratio = (ov_end - word.char_start) / word_len

    w_width = word.bbox.width
    new_x0 = word.bbox.x0 + left_ratio * w_width
    new_x1 = word.bbox.x0 + right_ratio * w_width
    return NormalizedBBox(new_x0, word.bbox.y0, new_x1, word.bbox.y1)


def map_span_to_bbox(
    page: PageData, char_start: int, char_end: int
) -> Optional[NormalizedBBox]:
    """Find all WordBox tokens overlapping [char_start, char_end) and merge tightly.

    Returns None if no WordBox overlaps the requested character range.
    """
    if char_start >= char_end or not page.words:
        return None

    overlapping_boxes: List[NormalizedBBox] = []
    for word in page.words:
        if word.char_end <= char_start:
            continue
        if word.char_start >= char_end:
            # Words are ordered by char_start in PageData
            break
        overlapping_boxes.append(_clip_word_bbox(word, char_start, char_end))

    if not overlapping_boxes:
        return None

    merged = overlapping_boxes[0]
    for box in overlapping_boxes[1:]:
        merged = merged.merge(box)
    return merged
