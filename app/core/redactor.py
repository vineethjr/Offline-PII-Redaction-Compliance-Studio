"""Irreversible PDF and image redaction engine using PyMuPDF (Phase 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import fitz
from PIL import Image, ImageDraw

from app.core.ingestion import DocumentSession
from app.schemas import DetectionItem, ReviewStatus


def redact_document(
    session: DocumentSession,
    detections: List[DetectionItem],
    output_path: str | Path,
) -> Path:
    """Permanently redact all APPROVED detections and export a sanitized PDF.

    - Digital & scanned PDFs: uses PyMuPDF `add_redact_annot` + `apply_redactions`
      with `PDF_REDACT_IMAGE_PIXELS` to destroy underlying text streams and pixels.
    - Image inputs (.jpg/.png): overwrites approved pixel regions directly and
      exports a metadata-free PDF.
    """
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    approved_by_page: Dict[int, List[DetectionItem]] = {}
    for det in detections:
        if det.status == ReviewStatus.APPROVED:
            approved_by_page.setdefault(det.page_index, []).append(det)

    if session.is_pdf:
        with fitz.open(str(session.source_path)) as doc:
            for page_idx, page_dets in approved_by_page.items():
                if page_idx < 0 or page_idx >= len(doc):
                    continue
                page = doc[page_idx]
                pw = float(page.rect.width)
                ph = float(page.rect.height)
                ox = float(page.rect.x0)
                oy = float(page.rect.y0)

                for det in page_dets:
                    x0, y0, x1, y1 = det.bbox.to_pdf_points(pw, ph)
                    rect = fitz.Rect(ox + x0, oy + y0, ox + x1, oy + y1)
                    page.add_redact_annot(rect, fill=(0, 0, 0))

                    # Remove clickable hyperlinks (e.g. mailto:/URI) overlapping redacted regions
                    for link in page.get_links():
                        link_rect = link.get("from")
                        if link_rect and fitz.Rect(link_rect).intersects(rect):
                            page.delete_link(link)

                    # Remove form widgets overlapping redacted regions
                    for widget in list(page.widgets() or []):
                        if widget.rect.intersects(rect):
                            page.delete_widget(widget)

                page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)

            _scrub_pdf_metadata(doc)
            doc.save(str(out_path), garbage=4, deflate=True, clean=True)
    else:
        # Image input -> pixel-level overwrite -> clean metadata-free PDF
        with Image.open(str(session.source_path)) as im:
            rgb = im.convert("RGB")
            draw = ImageDraw.Draw(rgb)
            w, h = rgb.size
            for det in approved_by_page.get(0, []):
                x0, y0, x1, y1 = det.bbox.to_pixels(w, h)
                draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))

            page_w_pt = session.pages[0].width_pt if session.pages else w * 72.0 / 200.0
            page_h_pt = session.pages[0].height_pt if session.pages else h * 72.0 / 200.0

            import io

            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            img_bytes = buf.getvalue()

        with fitz.open() as out_doc:
            page = out_doc.new_page(width=page_w_pt, height=page_h_pt)
            page.insert_image(page.rect, stream=img_bytes)
            _scrub_pdf_metadata(out_doc)
            out_doc.save(str(out_path), garbage=4, deflate=True, clean=True)

    return out_path


def _scrub_pdf_metadata(doc: fitz.Document) -> None:
    """Remove Info dictionary, XMP XML metadata, TOC outlines, and embedded files."""
    doc.set_metadata({})
    try:
        doc.del_xml_metadata()
    except Exception:
        pass
    try:
        doc.set_toc([])
    except Exception:
        pass
    try:
        for name in list(doc.embfile_names()):
            doc.embfile_del(name)
    except Exception:
        pass
