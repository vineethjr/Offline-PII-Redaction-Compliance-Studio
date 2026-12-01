"""Document ingestion, digital-vs-scanned routing, and ephemeral temp workspace."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import uuid

import fitz
from PIL import Image

from app.config import DIGITAL_TEXT_MIN_CHARS, RENDER_DPI
from app.core.ocr_engine import BaseOCREngine, RapidOCREngine
from app.schemas import NormalizedBBox, PageData, WordBox

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SUPPORTED_EXTS = {".pdf"} | SUPPORTED_IMAGE_EXTS


@dataclass
class DocumentSession:
    """Holds ingested pages and manages automatic cleanup of temporary page images."""

    document_id: str
    source_path: Path
    source_sha256: str
    is_pdf: bool
    pages: List[PageData] = field(default_factory=list)
    _temp_dir: Optional[tempfile.TemporaryDirectory] = field(default=None, repr=False)

    @property
    def temp_dir_path(self) -> Optional[Path]:
        if self._temp_dir is None:
            return None
        return Path(self._temp_dir.name)

    def close(self) -> None:
        """Delete all temporary rendered page images from disk."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "DocumentSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hash of a file in chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_digital_words(
    page: fitz.Page,
) -> Tuple[str, List[WordBox]]:
    """Extract native PDF words with normalized coordinates and character offsets."""
    raw_words = page.get_text("words", sort=True)
    if not raw_words:
        return "", []

    page_w = float(page.rect.width)
    page_h = float(page.rect.height)

    words: List[WordBox] = []
    text_parts: List[str] = []
    cursor = 0
    prev_block_line: Optional[Tuple[int, int]] = None

    for item in raw_words:
        x0, y0, x1, y1, word_text, block_no, line_no, _ = item
        token = str(word_text).strip()
        if not token:
            continue

        cur_block_line = (int(block_no), int(line_no))
        if words:
            sep = "\n" if cur_block_line != prev_block_line else " "
            text_parts.append(sep)
            cursor += len(sep)
        prev_block_line = cur_block_line

        char_start = cursor
        text_parts.append(token)
        cursor += len(token)
        char_end = cursor

        words.append(
            WordBox(
                text=token,
                bbox=NormalizedBBox.from_pdf_points(x0, y0, x1, y1, page_w, page_h),
                confidence=1.0,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return "".join(text_parts), words


def ingest_document(
    file_path: str | Path,
    ocr_engine: Optional[BaseOCREngine] = None,
    dpi: int = RENDER_DPI,
) -> DocumentSession:
    """Load a PDF or image, route digital vs scanned pages, and extract text + boxes."""
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTS)}")

    temp_dir = tempfile.TemporaryDirectory(prefix="pii_studio_")
    session = DocumentSession(
        document_id=str(uuid.uuid4()),
        source_path=path,
        source_sha256=compute_sha256(path),
        is_pdf=(ext == ".pdf"),
        _temp_dir=temp_dir,
    )

    def get_ocr() -> BaseOCREngine:
        nonlocal ocr_engine
        if ocr_engine is None:
            ocr_engine = RapidOCREngine()
        return ocr_engine

    try:
        if ext == ".pdf":
            with fitz.open(str(path)) as doc:
                for page_idx in range(len(doc)):
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=dpi, alpha=False)
                    img_bytes = pix.tobytes("png")

                    full_text, words = _extract_digital_words(page)
                    non_ws_len = len("".join(full_text.split()))
                    is_scanned = non_ws_len < DIGITAL_TEXT_MIN_CHARS
                    low_conf_count = 0

                    if is_scanned:
                        ocr = get_ocr()
                        full_text, words = ocr.extract_words(
                            img_bytes, pix.width, pix.height
                        )
                        low_conf_count = getattr(ocr, "last_low_conf_count", 0)

                    mean_conf = (
                        sum(w.confidence for w in words) / len(words)
                        if words
                        else (0.0 if is_scanned else 1.0)
                    )

                    session.pages.append(
                        PageData(
                            page_index=page_idx,
                            width_pt=float(page.rect.width),
                            height_pt=float(page.rect.height),
                            width_px=pix.width,
                            height_px=pix.height,
                            is_scanned=is_scanned,
                            full_text=full_text,
                            words=words,
                            image_path=None,
                            image_bytes=img_bytes,
                            mean_ocr_confidence=mean_conf,
                            low_conf_word_count=low_conf_count,
                        )
                    )
        else:
            img_bytes = path.read_bytes()
            with Image.open(path) as im:
                img_w, img_h = im.size

            ocr = get_ocr()
            full_text, words = ocr.extract_words(img_bytes, img_w, img_h)
            mean_conf = sum(w.confidence for w in words) / len(words) if words else 0.0
            session.pages.append(
                PageData(
                    page_index=0,
                    width_pt=img_w * 72.0 / dpi,
                    height_pt=img_h * 72.0 / dpi,
                    width_px=img_w,
                    height_px=img_h,
                    is_scanned=True,
                    full_text=full_text,
                    words=words,
                    image_path=None,
                    image_bytes=img_bytes,
                    mean_ocr_confidence=mean_conf,
                    low_conf_word_count=getattr(ocr, "last_low_conf_count", 0),
                )
            )
    except Exception:
        session.close()
        raise

    return session
