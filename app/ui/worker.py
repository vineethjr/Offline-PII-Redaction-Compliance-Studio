"""Background worker thread for non-blocking multi-document offline processing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QThread, Signal

from app.core.ingestion import DocumentSession, ingest_document
from app.core.pipeline import MultiModalPIIPipeline


class BatchProcessingWorker(QThread):
    """Runs ingestion, OCR, NLP, and CV detection for multiple documents off the UI thread."""

    progress_changed = Signal(str)
    document_ready = Signal(int, object, list, float)  # (index, DocumentSession, detections, elapsed)
    document_failed = Signal(int, str, str)            # (index, filename, error_msg)
    all_finished = Signal()

    def __init__(self, file_paths: List[Path], parent=None) -> None:
        super().__init__(parent)
        self.file_paths = [Path(p) for p in file_paths]
        self._pipeline: Optional[MultiModalPIIPipeline] = None

    def run(self) -> None:
        total = len(self.file_paths)
        for idx, path in enumerate(self.file_paths):
            session: Optional[DocumentSession] = None
            try:
                self.progress_changed.emit(
                    f"Processing ({idx + 1}/{total}): {path.name}..."
                )
                session = ingest_document(path)
                if self._pipeline is None:
                    self._pipeline = MultiModalPIIPipeline()
                detections, elapsed = self._pipeline.run(session.pages)
                self.document_ready.emit(idx, session, detections, elapsed)
            except Exception as exc:
                if session is not None:
                    session.close()
                self.document_failed.emit(idx, path.name, str(exc))

        self.progress_changed.emit(f"Finished processing {total} document(s).")
        self.all_finished.emit()
