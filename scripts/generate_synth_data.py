"""Deterministic, auto-annotated synthetic Indian PII benchmark dataset generator.

Generates 100% fictional digital and degraded-scanned PDFs with exact
ground-truth bounding boxes and PII labels for Phase 11 evaluation.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import fitz
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.core.validators import verhoeff_compute_check_digit  # noqa: E402
from app.schemas import PIICategory  # noqa: E402

FIRST_NAMES = ["Aarav", "Meera", "Arjun", "Kavita", "Rohan", "Priya", "Vikram", "Ananya", "Suresh", "Lakshmi"]
LAST_NAMES = ["Menon", "Nair", "Sharma", "Iyer", "Patel", "Verma", "Pillai", "Kulkarni", "Reddy", "Das"]
STREETS = ["MG Road", "Park Avenue", "Temple Street", "Station Road", "Gandhi Nagar"]
CITIES = [("Kochi", "Kerala", "682016"), ("Bengaluru", "Karnataka", "560001"), ("Pune", "Maharashtra", "411001"), ("Chennai", "Tamil Nadu", "600001")]
ORGS = ["State Bank of India", "Apollo Hospital", "CUSAT Research Lab", "National Insurance Co"]
PORTRAIT_PATH = ROOT_DIR / "tests" / "fixtures" / "fictional_portrait.jpg"


def _make_fictional_aadhaar(rng: random.Random) -> str:
    prefix = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    uid = prefix + verhoeff_compute_check_digit(prefix)
    return f"{uid[:4]} {uid[4:8]} {uid[8:]}"


def _make_fictional_pan(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return (
        "".join(rng.choice(letters) for _ in range(3))
        + "P"
        + rng.choice(letters)
        + f"{rng.randint(1000, 9999)}"
        + rng.choice(letters)
    )


def _insert_field(
    page: fitz.Page,
    x: float,
    y: float,
    label: str,
    value: str,
    category: PIICategory | None,
    gt_entities: List[dict],
    fontsize: int = 11,
) -> None:
    pw, ph = float(page.rect.width), float(page.rect.height)
    full = f"{label}{value}"
    page.insert_text((x, y), full, fontsize=fontsize)
    if category is not None and label:
        label_w = fitz.get_text_length(label, fontname="helv", fontsize=fontsize)
        val_w = fitz.get_text_length(value, fontname="helv", fontsize=fontsize)
        vx0 = (x + label_w) / pw
        vx1 = (x + label_w + val_w) / pw
        vy0 = (y - fontsize * 0.9) / ph
        vy1 = (y + fontsize * 0.3) / ph
        gt_entities.append(
            {
                "page_index": 0,
                "category": category.value,
                "text": value,
                "bbox": [max(0.0, vx0), max(0.0, vy0), min(1.0, vx1), min(1.0, vy1)],
            }
        )


def _degrade_to_scanned_pdf(digital_pdf: Path, scanned_pdf: Path, rng: random.Random) -> None:
    with fitz.open(str(digital_pdf)) as doc:
        page = doc[0]
        pix = page.get_pixmap(dpi=160, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Mild realistic scan noise + slight rotation + JPEG compression
        angle = rng.uniform(-1.0, 1.0)
        img = img.rotate(angle, fillcolor=(255, 255, 255))
        arr = np.array(img, dtype=np.int16)
        noise = rng.randint(2, 5)
        rng_np = np.random.default_rng(rng.randint(0, 100000))
        arr = np.clip(arr + rng_np.integers(-noise, noise + 1, size=arr.shape), 0, 255).astype(np.uint8)
        noisy_img = Image.fromarray(arr)

        buf = io.BytesIO()
        noisy_img.save(buf, format="JPEG", quality=82)
        buf.seek(0)

        out = fitz.open()
        out_p = out.new_page(width=page.rect.width, height=page.rect.height)
        out_p.insert_image(out_p.rect, stream=buf.getvalue())
        out.save(str(scanned_pdf))
        out.close()


def generate_benchmark(output_dir: Path, count: int = 15, seed: int = 42) -> Path:
    rng = random.Random(seed)
    dig_dir = output_dir / "digital"
    scan_dir = output_dir / "scanned"
    dig_dir.mkdir(parents=True, exist_ok=True)
    scan_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[dict] = []
    for idx in range(count):
        doc_id = f"synth_{idx:03d}"
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        city, state, pin = rng.choice(CITIES)
        addr = f"{rng.randint(10, 99)} {rng.choice(STREETS)}, {city}, {state} {pin}"
        aadhaar = _make_fictional_aadhaar(rng)
        pan = _make_fictional_pan(rng)
        phone = f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"
        email = f"{name.lower().replace(' ', '.')}.{idx}@example.org"
        dob = f"{rng.randint(10, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1975, 2002)}"
        acct = "".join(str(rng.randint(0, 9)) for _ in range(12))
        uhid = f"UHID-2024-{rng.randint(1000, 9999)}"
        org = rng.choice(ORGS)

        dig_path = dig_dir / f"{doc_id}.pdf"
        scan_path = scan_dir / f"{doc_id}.pdf"
        gt_entities: List[dict] = []

        doc = fitz.open()
        page = doc.new_page(width=595, height=550)
        page.insert_text((50, 45), "FICTIONAL SAMPLE - SYNTHETIC BENCHMARK", fontsize=12)

        include_face = (idx % 2 == 0) and PORTRAIT_PATH.is_file()
        if include_face:
            face_rect = fitz.Rect(420, 65, 545, 190)
            page.insert_image(face_rect, filename=str(PORTRAIT_PATH))
            gt_entities.append(
                {
                    "page_index": 0,
                    "category": PIICategory.FACE.value,
                    "text": "",
                    "bbox": [420 / 595.0, 65 / 550.0, 545 / 595.0, 190 / 550.0],
                }
            )

        _insert_field(page, 50, 90, "Patient Name: ", name, PIICategory.PERSON_NAME, gt_entities)
        _insert_field(page, 50, 120, "Address: ", addr, PIICategory.ADDRESS, gt_entities)
        _insert_field(page, 50, 150, "Aadhaar: ", aadhaar, PIICategory.AADHAAR_LIKE, gt_entities)
        _insert_field(page, 50, 180, "PAN: ", pan, PIICategory.PAN_LIKE, gt_entities)
        _insert_field(page, 50, 210, "DOB: ", dob, PIICategory.DATE_OF_BIRTH, gt_entities)
        _insert_field(page, 50, 240, "Mobile: ", phone, PIICategory.PHONE_NUMBER, gt_entities)
        _insert_field(page, 50, 270, "Email: ", email, PIICategory.EMAIL, gt_entities)
        _insert_field(page, 50, 300, "Account No: ", acct, PIICategory.BANK_ACCOUNT, gt_entities)
        _insert_field(page, 50, 330, "UHID: ", uhid, PIICategory.MEDICAL_ID, gt_entities)
        _insert_field(page, 50, 360, "Organization: ", org, PIICategory.ORGANIZATION, gt_entities)
        # Non-PII distractor date
        _insert_field(page, 50, 395, "Invoice Date: ", "01/12/2026", None, gt_entities)

        ref_text = page.get_text("text")
        doc.save(str(dig_path))
        doc.close()

        _degrade_to_scanned_pdf(dig_path, scan_path, rng)
        manifest.append(
            {
                "doc_id": doc_id,
                "digital_pdf": str(dig_path),
                "scanned_pdf": str(scan_path),
                "reference_text": ref_text,
                "entities": gt_entities,
            }
        )

    gt_path = output_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {count} synthetic digital + scanned pairs -> {gt_path}")
    return gt_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "data" / "benchmark")
    args = parser.parse_args()
    generate_benchmark(args.out, count=args.count)


if __name__ == "__main__":
    main()
