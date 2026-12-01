"""Tests for Phase 6: Offline OpenCV YuNet face detection & MultiModalPIIPipeline."""

from pathlib import Path
import fitz
from PIL import Image

from app.core.cv_face import FaceDetectorCV
from app.core.ingestion import ingest_document
from app.core.pipeline import MultiModalPIIPipeline
from app.core.validators import verhoeff_compute_check_digit
from app.schemas import DetectionMethod, PIICategory, PageData

FIXTURE_PORTRAIT = Path(__file__).resolve().parent / "fixtures" / "fictional_portrait.jpg"


def test_blank_image_yields_no_faces(tmp_path: Path):
    blank = tmp_path / "blank.png"
    Image.new("RGB", (600, 400), color="white").save(str(blank))
    page = PageData(
        page_index=0,
        width_pt=595.0,
        height_pt=400.0,
        width_px=600,
        height_px=400,
        is_scanned=True,
        image_path=str(blank),
    )
    assert FaceDetectorCV().detect(page) == []


def test_missing_image_path_returns_empty():
    page = PageData(0, 595.0, 842.0, 1000, 1400, False, image_path=None)
    assert FaceDetectorCV().detect(page) == []


def test_multimodal_fictional_id_card_pdf(tmp_path: Path):
    assert FIXTURE_PORTRAIT.is_file(), "Fictional portrait fixture missing"
    uid = "45678912345" + verhoeff_compute_check_digit("45678912345")

    pdf_path = tmp_path / "fictional_id_card.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=400)
    # Place portrait on left side and text fields on right side
    page.insert_image(fitz.Rect(40, 60, 190, 210), filename=str(FIXTURE_PORTRAIT))
    page.insert_text(
        (220, 90),
        (
            "FICTIONAL SAMPLE ID CARD\n"
            "Name: Arjun Menon\n"
            "DOB: 14/08/1996\n"
            f"Aadhaar: {uid}\n"
            "PAN: ABCPE1234F\n"
        ),
        fontsize=12,
    )
    doc.save(str(pdf_path))
    doc.close()

    pipeline = MultiModalPIIPipeline()
    with ingest_document(pdf_path) as session:
        detections, elapsed = pipeline.run(session.pages)
        assert elapsed >= 0.0

        faces = [d for d in detections if d.category == PIICategory.FACE]
        assert len(faces) == 1
        face = faces[0]
        assert face.method == DetectionMethod.CV_FACE
        assert face.preview_text == "[HUMAN FACE]"
        assert face.confidence >= 0.60
        # Face should be localized on the left half where the portrait was inserted
        assert face.bbox.x1 < 0.45

        cats = {d.category for d in detections}
        assert {
            PIICategory.FACE,
            PIICategory.PERSON_NAME,
            PIICategory.DATE_OF_BIRTH,
            PIICategory.AADHAAR_LIKE,
            PIICategory.PAN_LIKE,
        }.issubset(cats)
