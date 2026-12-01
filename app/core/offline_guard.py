"""Offline readiness verification for local models and runtime dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from app.config import SPACY_LOCAL_DIR, SPACY_MODEL_NAME, YUNET_MODEL_PATH


@dataclass
class OfflineReadinessReport:
    """Status of local offline models and required packages."""

    yunet_ready: bool
    spacy_ready: bool
    rapidocr_ready: bool
    pymupdf_ready: bool

    @property
    def all_ready(self) -> bool:
        return (
            self.yunet_ready
            and self.spacy_ready
            and self.rapidocr_ready
            and self.pymupdf_ready
        )

    def to_dict(self) -> Dict[str, bool]:
        return {
            "yunet_face_model": self.yunet_ready,
            "spacy_ner_model": self.spacy_ready,
            "rapidocr_onnx": self.rapidocr_ready,
            "pymupdf": self.pymupdf_ready,
        }


def check_offline_readiness() -> OfflineReadinessReport:
    """Verify that required libraries and local model files exist without network access."""
    yunet_ready = YUNET_MODEL_PATH.is_file() and YUNET_MODEL_PATH.stat().st_size > 0

    spacy_ready = False
    try:
        import spacy  # noqa: F401

        if SPACY_LOCAL_DIR.is_dir():
            spacy_ready = True
        else:
            spacy_ready = spacy.util.is_package(SPACY_MODEL_NAME)
    except ImportError:
        spacy_ready = False

    rapidocr_ready = False
    try:
        import rapidocr_onnxruntime  # noqa: F401

        rapidocr_ready = True
    except ImportError:
        rapidocr_ready = False

    pymupdf_ready = False
    try:
        import fitz  # noqa: F401

        pymupdf_ready = True
    except ImportError:
        pymupdf_ready = False

    return OfflineReadinessReport(
        yunet_ready=yunet_ready,
        spacy_ready=spacy_ready,
        rapidocr_ready=rapidocr_ready,
        pymupdf_ready=pymupdf_ready,
    )
