"""Background worker thread for non-blocking offline document processing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal

from app.core.ingestion import DocumentSession, ingest_document
from app.core.pipeline import MultiModalPIIPipeline


class ProcessingWorker(QThread):
    """Runs document ingestion, OCR, NLP, and CV face detection off the UI thread."""

    progress_changed = Signal(str)
    finished_ok = Signal(object, list, float)  # (DocumentSession, List[DetectionItem], elapsed_sec)
    failed = Signal(str)

    def __init__(self, file_path: Path, parent=None) -> None:
        super().__init__(parent)
        self.file_path = Path(file_path)
        self._pipeline: Optional[MultiModalPIIPipeline] = None

    def run(self) -> None:
        session: Optional[DocumentSession] = None
        try:
            self.progress_changed.emit("Ingesting document and running offline OCR...")
            session = ingest_document(self.file_path)

            self.progress_changed.emit("Running hybrid PII (Regex + NLP + Face CV)...")
            if self._pipeline is None:
                self._pipeline = MultiModalPIIPipeline()
            detections, elapsed = self._pipeline.run(session.pages)

            self.progress_changed.emit(
                f"Completed {len(session.pages)} page(s) in {elapsed:.2f}s — {len(detections)} detection(s)."
            )
            self.finished_ok.emit(session, detections, elapsed)
        except Exception as exc:
            if session is not None:
                session.close()
            self.failed.emit(str(exc))
