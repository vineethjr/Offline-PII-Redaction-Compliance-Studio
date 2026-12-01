"""Integration tests for Phase 3: PDF/Image ingestion and offline RapidOCR."""

from pathlib import Path
import fitz
from PIL import Image, ImageDraw, ImageFont

from app.core.ingestion import ingest_document
from app.core.ocr_engine import RapidOCREngine


def _assert_word_offsets_valid(page_data):
    assert len(page_data.words) > 0
    for w in page_data.words:
        assert page_data.full_text[w.char_start:w.char_end] == w.text
        assert 0.0 <= w.bbox.x0 <= w.bbox.x1 <= 1.0
        assert 0.0 <= w.bbox.y0 <= w.bbox.y1 <= 1.0


def test_digital_multipage_pdf_ingestion(tmp_path: Path):
    pdf_path = tmp_path / "digital_sample.pdf"
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text((72, 100), "Applicant Name: Aarav Menon\nPAN: ABCDE1234F", fontsize=14)
    p1 = doc.new_page()
    p1.insert_text((72, 100), "Phone: 9876543210\nEmail: aarav@example.com", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    with ingest_document(pdf_path) as session:
        assert session.is_pdf is True
        assert len(session.pages) == 2
        assert session.pages[0].is_scanned is False
        assert session.pages[1].is_scanned is False
        assert "ABCDE1234F" in session.pages[0].full_text
        assert "9876543210" in session.pages[1].full_text
        _assert_word_offsets_valid(session.pages[0])
        _assert_word_offsets_valid(session.pages[1])
        temp_dir = session.temp_dir_path
        assert temp_dir is not None and temp_dir.exists()

    # Temp directory must be cleaned up after context exit
    assert not temp_dir.exists()


def test_scanned_pdf_and_png_ocr_ingestion(tmp_path: Path):
    # Create a clean synthetic image with text
    img_path = tmp_path / "scanned_page.png"
    img = Image.new("RGB", (900, 300), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 32)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 60), "Name: Meera Nair", fill="black", font=font)
    draw.text((40, 140), "PAN: XYZAB9876C", fill="black", font=font)
    img.save(str(img_path))

    # Wrap that image inside a PDF with NO text layer (simulating a scanned PDF)
    scanned_pdf = tmp_path / "scanned_sample.pdf"
    pdf_doc = fitz.open()
    page = pdf_doc.new_page(width=595, height=200)
    page.insert_image(page.rect, filename=str(img_path))
    pdf_doc.save(str(scanned_pdf))
    pdf_doc.close()

    ocr = RapidOCREngine()

    # Test scanned PDF routing + OCR
    with ingest_document(scanned_pdf, ocr_engine=ocr) as session:
        assert len(session.pages) == 1
        p0 = session.pages[0]
        assert p0.is_scanned is True
        assert "Meera" in p0.full_text or "MEERA" in p0.full_text.upper()
        assert "XYZAB9876C" in p0.full_text
        _assert_word_offsets_valid(p0)

    # Test direct PNG ingestion + OCR
    with ingest_document(img_path, ocr_engine=ocr) as session:
        assert session.is_pdf is False
        assert len(session.pages) == 1
        p0 = session.pages[0]
        assert p0.is_scanned is True
        assert "XYZAB9876C" in p0.full_text
        _assert_word_offsets_valid(p0)
