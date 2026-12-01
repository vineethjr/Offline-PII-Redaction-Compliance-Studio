"""Centralized configuration for the offline PII Redaction Studio.

All paths are resolved dynamically relative to the project root so no
hardcoded user paths are required.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

from app.schemas import PIICategory

# Project root directory
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Local model storage (populated once via scripts/download_models.py)
MODELS_DIR: Path = BASE_DIR / "models"
YUNET_MODEL_PATH: Path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SPACY_MODEL_NAME: str = "en_core_web_sm"
SPACY_LOCAL_DIR: Path = MODELS_DIR / "spacy" / SPACY_MODEL_NAME

# Runtime local storage (ignored by git)
DATA_DIR: Path = BASE_DIR / "data"
AUDIT_DB_PATH: Path = DATA_DIR / "audit_log.db"

# Processing defaults (tuned for 8 GB RAM CPU-only Windows laptops)
RENDER_DPI: int = 200
DIGITAL_TEXT_MIN_CHARS: int = 20
FACE_CONFIDENCE_THRESHOLD: float = 0.60
OCR_CONFIDENCE_THRESHOLD: float = 0.45

# Distinguishable hex colors for UI bounding-box overlays by PII category
CATEGORY_COLORS: Dict[PIICategory, str] = {
    PIICategory.PERSON_NAME: "#2563EB",     # Blue
    PIICategory.ADDRESS: "#0891B2",         # Cyan
    PIICategory.PHONE_NUMBER: "#D97706",    # Amber
    PIICategory.EMAIL: "#EA580C",           # Orange
    PIICategory.AADHAAR_LIKE: "#DC2626",    # Red
    PIICategory.PAN_LIKE: "#B91C1C",        # Dark Red
    PIICategory.DATE_OF_BIRTH: "#CA8A04",   # Yellow-Gold
    PIICategory.BANK_ACCOUNT: "#9333EA",    # Purple
    PIICategory.MEDICAL_ID: "#0D9488",      # Teal
    PIICategory.APPLICATION_ID: "#7C3AED",  # Violet
    PIICategory.IP_ADDRESS: "#0284C7",      # Sky Blue
    PIICategory.ORGANIZATION: "#4F46E5",    # Indigo
    PIICategory.FACE: "#DB2777",            # Magenta
    PIICategory.QR_CODE: "#BE123C",         # Rose-Red
    PIICategory.SIGNATURE: "#0EA5E9",       # Cyan-Blue
    PIICategory.MANUAL_CUSTOM: "#16A34A",   # Green
}


def ensure_runtime_dirs() -> None:
    """Create local data and model directories if missing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def enforce_offline_env() -> None:
    """Set environment variables to prevent silent network calls by ML libraries."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
