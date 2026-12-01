"""Automated post-redaction security & leakage verification (Phase 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import fitz
import numpy as np

from app.schemas import DetectionItem, PIICategory, ReviewStatus


@dataclass
class LeakageReport:
    """Structured result of post-redaction PDF security verification."""

    passed: bool
    checks_run: int
    failures: List[str] = field(default_factory=list)


def verify_redacted_pdf(
    pdf_path: str | Path,
    detections: List[DetectionItem],
) -> LeakageReport:
    """Verify that approved detections are irreversibly removed from the exported PDF.

    Checks performed (without storing raw PII in failure messages):
    1. Extracted text (`get_text("text")`) does not contain approved sensitive strings.
    2. PDF search (`page.search_for(...)`) returns zero hits for approved strings.
    3. Decompressed PDF page content streams do not contain approved strings.
    4. Pixel regions for approved FACE/MANUAL/scanned regions are solidly overwritten.
    5. Standard PDF metadata fields are scrubbed.
    """
    path = Path(pdf_path)
    if not path.is_file():
        return LeakageReport(passed=False, checks_run=1, failures=["Exported PDF file missing."])

    approved = [d for d in detections if d.status == ReviewStatus.APPROVED]
    failures: List[str] = []
    checks_run = 0

    with fitz.open(str(path)) as doc:
        # 1. Metadata, TOC & embedded-file checks
        checks_run += 1
        meta = doc.metadata or {}
        non_empty_meta = [k for k, v in meta.items() if v and k != "format"]
        if non_empty_meta:
            failures.append(f"Metadata not scrubbed: {non_empty_meta}")

        checks_run += 1
        if doc.embfile_count() > 0:
            failures.append("Embedded file attachments not scrubbed.")

        checks_run += 1
        if doc.get_toc():
            failures.append("PDF TOC/bookmarks not scrubbed.")

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_approved = [d for d in approved if d.page_index == page_idx]
            if not page_approved:
                continue

            extracted_text = page.get_text("text")
            stream_bytes = b""
            for xref in page.get_contents():
                try:
                    stream_bytes += doc.xref_stream(xref) or b""
                except Exception:
                    pass
            stream_text = stream_bytes.decode("latin-1", errors="ignore")

            pix = page.get_pixmap(dpi=150, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            pw, ph = float(page.rect.width), float(page.rect.height)
            ox, oy = float(page.rect.x0), float(page.rect.y0)
            page_links = page.get_links()

            for det in page_approved:
                raw = det.raw_text.strip()
                if len(raw) >= 4:
                    checks_run += 1
                    if raw in extracted_text:
                        failures.append(
                            f"Page {page_idx + 1}: Redacted {det.category.value} still present in extracted text."
                        )
                    checks_run += 1
                    if page.search_for(raw):
                        failures.append(
                            f"Page {page_idx + 1}: Redacted {det.category.value} still searchable via PDF search."
                        )
                    checks_run += 1
                    if raw in stream_text:
                        failures.append(
                            f"Page {page_idx + 1}: Redacted {det.category.value} found in raw PDF content stream."
                        )

                # Verify no clickable link annotation remains over redacted region
                checks_run += 1
                px0, py0, px1, py1 = det.bbox.to_pdf_points(pw, ph)
                det_rect = fitz.Rect(ox + px0, oy + py0, ox + px1, oy + py1)
                for link in page_links:
                    lr = link.get("from")
                    if lr and fitz.Rect(lr).intersects(det_rect):
                        failures.append(
                            f"Page {page_idx + 1}: Hyperlink annotation still intersects redacted {det.category.value}."
                        )
                        break

                # Pixel-level destruction check for ALL approved detections (digital, scanned, face, QR)
                checks_run += 1
                x0, y0, x1, y1 = det.bbox.to_pixels(pix.width, pix.height)
                dx = max(1, int((x1 - x0) * 0.2))
                dy = max(1, int((y1 - y0) * 0.2))
                ix0, iy0 = min(pix.width - 1, x0 + dx), min(pix.height - 1, y0 + dy)
                ix1, iy1 = max(ix0 + 1, x1 - dx), max(iy0 + 1, y1 - dy)
                patch = arr[iy0:iy1, ix0:ix1]
                if patch.size > 0 and float(patch.mean()) > 25.0:
                    failures.append(
                        f"Page {page_idx + 1}: Visual region for {det.category.value} is not solidly redacted."
                    )

    return LeakageReport(
        passed=(len(failures) == 0),
        checks_run=checks_run,
        failures=failures,
    )
