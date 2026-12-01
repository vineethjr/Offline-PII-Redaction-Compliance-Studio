"""One-time setup script to download and cache required models for offline use.

Run this script ONCE while connected to the internet after installing
requirements.txt. Subsequent application runs operate 100% offline.
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import (  # noqa: E402
    MODELS_DIR,
    SPACY_LOCAL_DIR,
    SPACY_MODEL_NAME,
    YUNET_MODEL_PATH,
    ensure_runtime_dirs,
)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def download_yunet() -> None:
    if YUNET_MODEL_PATH.is_file() and YUNET_MODEL_PATH.stat().st_size > 0:
        print(f"[OK] YuNet model already exists: {YUNET_MODEL_PATH}")
        return
    print(f"[Downloading] YuNet face detector -> {YUNET_MODEL_PATH}")
    urllib.request.urlretrieve(YUNET_URL, str(YUNET_MODEL_PATH))
    print(f"[OK] Downloaded YuNet ({YUNET_MODEL_PATH.stat().st_size} bytes)")


def download_spacy_model() -> None:
    if SPACY_LOCAL_DIR.is_dir():
        print(f"[OK] Local spaCy model already cached at: {SPACY_LOCAL_DIR}")
        return
    print(f"[Installing] spaCy model '{SPACY_MODEL_NAME}'...")
    subprocess.check_call([sys.executable, "-m", "spacy", "download", SPACY_MODEL_NAME])
    import spacy

    nlp = spacy.load(SPACY_MODEL_NAME)
    SPACY_LOCAL_DIR.parent.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(SPACY_LOCAL_DIR)
    print(f"[OK] Cached spaCy model locally at: {SPACY_LOCAL_DIR}")


def warm_rapidocr() -> None:
    print("[Checking] RapidOCR ONNX models...")
    from rapidocr_onnxruntime import RapidOCR

    _ = RapidOCR()
    print("[OK] RapidOCR ONNX models initialized and cached locally.")


def main() -> None:
    ensure_runtime_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_yunet()
    download_spacy_model()
    warm_rapidocr()
    print("\nAll offline models are ready. You may now disconnect from the internet.")


if __name__ == "__main__":
    main()
