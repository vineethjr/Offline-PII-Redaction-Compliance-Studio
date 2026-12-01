"""Offline Computer Vision detectors: OpenCV YuNet Face & QR Code detection."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from app.config import FACE_CONFIDENCE_THRESHOLD, YUNET_MODEL_PATH
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    PageData,
    ReviewStatus,
)


def _load_page_bgr(page: PageData) -> Optional[np.ndarray]:
    """Load page image into BGR ndarray from in-memory bytes or fallback file path."""
    if page.image_bytes:
        arr = np.frombuffer(page.image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    if page.image_path:
        img_path = Path(page.image_path)
        if img_path.is_file():
            img = cv2.imread(str(img_path))
            if img is not None and img.size > 0:
                return img
    return None


class FaceDetectorCV:
    """Offline face detector backed by OpenCV's lightweight YuNet ONNX model."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        score_threshold: float = FACE_CONFIDENCE_THRESHOLD,
        max_side: int = 1280,
        box_padding: float = 0.04,
    ) -> None:
        self.model_path = Path(model_path or YUNET_MODEL_PATH)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Offline YuNet face model not found at {self.model_path}. "
                "Run scripts/download_models.py while online first."
            )
        self.score_threshold = score_threshold
        self.max_side = max_side
        self.box_padding = box_padding
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            score_threshold=self.score_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        """Run face detection across all document pages."""
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        """Detect human faces on a single PageData."""
        image = _load_page_bgr(page)
        if image is None:
            return []

        orig_h, orig_w = image.shape[:2]
        longest = max(orig_h, orig_w)
        if longest > self.max_side:
            scale = self.max_side / float(longest)
            resized_w = max(1, int(round(orig_w * scale)))
            resized_h = max(1, int(round(orig_h * scale)))
            proc_img = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        else:
            resized_w, resized_h = orig_w, orig_h
            proc_img = image

        self._detector.setInputSize((resized_w, resized_h))
        _, faces = self._detector.detect(proc_img)
        if faces is None or len(faces) == 0:
            return []

        detections: List[DetectionItem] = []
        for face in faces:
            x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
            score = float(face[-1])
            if w <= 0 or h <= 0 or score < self.score_threshold:
                continue

            pad_x = w * self.box_padding
            pad_y = h * self.box_padding
            bbox = NormalizedBBox.from_pixels(
                x - pad_x,
                y - pad_y,
                x + w + pad_x,
                y + h + pad_y,
                resized_w,
                resized_h,
            )
            detections.append(
                DetectionItem(
                    page_index=page.page_index,
                    category=PIICategory.FACE,
                    bbox=bbox,
                    confidence=score,
                    method=DetectionMethod.CV_FACE,
                    raw_text="",
                    preview_text="[HUMAN FACE]",
                    rationale=f"OpenCV YuNet face detection (score={score:.2f})",
                    status=ReviewStatus.PENDING,
                )
            )

        return detections


class QRCodeDetectorCV:
    """Offline QR code detector to prevent demographic PII leakage via ID card QR codes."""

    def __init__(self, box_padding: float = 0.03) -> None:
        self.box_padding = box_padding
        self._qr = cv2.QRCodeDetector()

    def detect_pages(self, pages: List[PageData]) -> List[DetectionItem]:
        results: List[DetectionItem] = []
        for page in pages:
            results.extend(self.detect(page))
        return results

    def detect(self, page: PageData) -> List[DetectionItem]:
        image = _load_page_bgr(page)
        if image is None:
            return []

        orig_h, orig_w = image.shape[:2]
        ok, points = self._qr.detectMulti(image)
        if not ok or points is None or len(points) == 0:
            return []

        detections: List[DetectionItem] = []
        for poly in points:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            w, h = x1 - x0, y1 - y0
            if w < 12 or h < 12:
                continue
            pad_x = w * self.box_padding
            pad_y = h * self.box_padding
            bbox = NormalizedBBox.from_pixels(
                x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y, orig_w, orig_h
            )
            detections.append(
                DetectionItem(
                    page_index=page.page_index,
                    category=PIICategory.QR_CODE,
                    bbox=bbox,
                    confidence=0.95,
                    method=DetectionMethod.CV_QR,
                    raw_text="",
                    preview_text="[QR CODE]",
                    rationale="OpenCV QRCodeDetector (may encode embedded PII)",
                    status=ReviewStatus.PENDING,
                )
            )
        return detections
