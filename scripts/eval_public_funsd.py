"""Optional public dataset (FUNSD) OCR evaluation adapter.

Download FUNSD (https://guillaumejaume.github.io/FUNSD/) into `data/funsd/`
with `images/` and `annotations/` subdirectories, then run this script
offline to measure real-world scanned form OCR CER and WER.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.core.metrics import compute_cer, compute_wer  # noqa: E402
from app.core.ocr_engine import BaseOCREngine, RapidOCREngine  # noqa: E402


def evaluate_funsd_sample(
    image_path: Path,
    annotation_json_path: Path,
    ocr_engine: BaseOCREngine,
) -> Dict[str, float]:
    """Evaluate OCR CER & WER on a single FUNSD image + annotation JSON pair."""
    ann = json.loads(annotation_json_path.read_text(encoding="utf-8"))
    ref_tokens: List[str] = []
    for block in ann.get("form", []):
        txt = str(block.get("text", "")).strip()
        if txt:
            ref_tokens.append(txt)
    ref_text = " ".join(ref_tokens)

    with Image.open(image_path) as im:
        w, h = im.size
    hyp_text, _ = ocr_engine.extract_words(image_path, w, h)

    return {
        "cer": compute_cer(ref_text, hyp_text),
        "wer": compute_wer(ref_text, hyp_text),
    }


def main() -> None:
    funsd_dir = ROOT_DIR / "data" / "funsd"
    img_dir = funsd_dir / "images"
    ann_dir = funsd_dir / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        print(f"FUNSD dataset not found at {funsd_dir}. Place images/ and annotations/ there.")
        return

    ocr = RapidOCREngine()
    cers, wers = [], []
    for ann_file in sorted(ann_dir.glob("*.json")):
        img_file = img_dir / f"{ann_file.stem}.png"
        if not img_file.is_file():
            continue
        res = evaluate_funsd_sample(img_file, ann_file, ocr)
        cers.append(res["cer"])
        wers.append(res["wer"])

    if cers:
        print(f"FUNSD ({len(cers)} docs) | Mean CER={sum(cers)/len(cers):.4f} | Mean WER={sum(wers)/len(wers):.4f}")


if __name__ == "__main__":
    main()
