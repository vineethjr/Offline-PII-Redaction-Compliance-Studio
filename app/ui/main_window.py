"""PySide6 main application window: Multi-document offline redaction studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import tempfile
from typing import Dict, List, Optional
import zipfile

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app import __version__
from app.core.ingestion import DocumentSession
from app.core.offline_guard import check_offline_readiness
from app.core.triage import compute_page_triage
from app.schemas import AuditRecord, DetectionItem, ReviewStatus
from app.storage.database import AuditDatabase
from app.ui.document_canvas import DocumentCanvas
from app.ui.review_panel import ReviewPanel
from app.ui.worker import BatchProcessingWorker

_STUDIO_QSS = """
QMainWindow {
    background-color: #0F172A;
    color: #E2E8F0;
}
QToolBar {
    background-color: #1E293B;
    border-bottom: 1px solid #334155;
    spacing: 6px;
    padding: 4px 8px;
}
QToolButton {
    background-color: #334155;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 5px 10px;
    font-weight: 600;
}
QToolButton:hover {
    background-color: #475569;
}
QToolButton:checked {
    background-color: #0F766E;
    border-color: #14B8A6;
}
QToolButton:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #334155;
}
QFrame#SidebarCard {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
}
QListWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px;
}
QListWidget::item {
    padding: 6px;
    border-bottom: 1px solid #1E293B;
}
QListWidget::item:selected {
    background-color: #0F766E;
    color: #FFFFFF;
}
QPushButton {
    background-color: #334155;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 6px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:disabled {
    background-color: #1E293B;
    color: #64748B;
}
QPushButton#PrimaryGreen {
    background-color: #16A34A;
    border-color: #22C55E;
    color: #FFFFFF;
}
QPushButton#PrimaryGreen:hover {
    background-color: #15803D;
}
QPushButton#PrimaryTeal {
    background-color: #0F766E;
    border-color: #14B8A6;
    color: #FFFFFF;
}
QPushButton#PrimaryTeal:hover {
    background-color: #115E59;
}
QComboBox {
    background-color: #0F172A;
    color: #F8FAFC;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 4px 8px;
}
QStatusBar {
    background-color: #1E293B;
    color: #CBD5E1;
    border-top: 1px solid #334155;
}
"""


@dataclass
class DocumentEntry:
    """Tracks one uploaded document, its detections, triage flag, and redacted output."""

    session: DocumentSession
    detections: List[DetectionItem] = field(default_factory=list)
    processing_duration_sec: float = 0.0
    is_flagged: bool = False
    triage_reason: str = ""
    redacted_pdf_path: Optional[Path] = None
    redacted_page_bytes: Dict[int, bytes] = field(default_factory=dict)
    leakage_passed: Optional[bool] = None


class MainWindow(QMainWindow):
    """Primary desktop interface for the Privacy-First Offline PII Redaction Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            f"Privacy-First Offline PII Redaction Studio v{__version__}"
        )
        self.resize(1380, 860)
        self.setStyleSheet(_STUDIO_QSS)

        self._documents: List[DocumentEntry] = []
        self._active_doc_idx: int = -1
        self._current_page_idx: int = 0
        self._selected_detection_id: Optional[str] = None
        self._worker: Optional[BatchProcessingWorker] = None
        self._redacted_staging_dir = tempfile.TemporaryDirectory(prefix="pii_redacted_")
        self._audit_db = AuditDatabase()

        self._build_toolbar()
        self._build_central_workspace()
        self._build_status_bar()
        self._update_nav_state()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main Controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.action_open = QAction("Upload Documents", self)
        self.action_open.setShortcut("Ctrl+O")
        self.action_open.triggered.connect(self.open_documents_dialog)
        toolbar.addAction(self.action_open)

        toolbar.addSeparator()

        self.action_prev_page = QAction("◀ Prev", self)
        self.action_prev_page.triggered.connect(self.prev_page)
        toolbar.addAction(self.action_prev_page)

        self.page_indicator = QLabel(" Page 0 / 0 ")
        self.page_indicator.setStyleSheet("padding: 0 8px; font-weight: bold;")
        toolbar.addWidget(self.page_indicator)

        self.action_next_page = QAction("Next ▶", self)
        self.action_next_page.triggered.connect(self.next_page)
        toolbar.addAction(self.action_next_page)

        toolbar.addSeparator()

        self.action_fit = QAction("Fit Page", self)
        toolbar.addAction(self.action_fit)

        self.action_show_boxes = QAction("Show Identified Boxes", self)
        self.action_show_boxes.setCheckable(True)
        self.action_show_boxes.setChecked(True)
        toolbar.addAction(self.action_show_boxes)

        self.action_preview_redacted = QAction("Preview Redacted", self)
        self.action_preview_redacted.setCheckable(True)
        self.action_preview_redacted.setChecked(False)
        toolbar.addAction(self.action_preview_redacted)

        self.action_draw_box = QAction("Draw Manual Box", self)
        self.action_draw_box.setCheckable(True)
        self.action_draw_box.setEnabled(False)
        toolbar.addAction(self.action_draw_box)

        toolbar.addSeparator()

        self.action_redact_all = QAction("Redact Documents", self)
        self.action_redact_all.setEnabled(False)
        self.action_redact_all.triggered.connect(self.redact_all_documents)
        toolbar.addAction(self.action_redact_all)

        self.action_download_all = QAction("Download All (.zip)", self)
        self.action_download_all.setEnabled(False)
        self.action_download_all.triggered.connect(self.download_all_redacted)
        toolbar.addAction(self.action_download_all)

        toolbar.addSeparator()

        self.action_audit = QAction("Audit History", self)
        self.action_audit.triggered.connect(self._on_audit_clicked)
        toolbar.addAction(self.action_audit)

    def _build_central_workspace(self) -> None:
        splitter = QSplitter(Qt.Horizontal)

        # Left Sidebar: Multi-Document Queue + Flagged Filter + Per-Doc Download
        doc_card = QFrame()
        doc_card.setObjectName("SidebarCard")
        doc_card.setMinimumWidth(260)
        doc_layout = QVBoxLayout(doc_card)
        doc_layout.setContentsMargins(8, 8, 8, 8)
        doc_layout.setSpacing(6)

        doc_hdr = QLabel("Uploaded Documents")
        doc_hdr.setStyleSheet("font-weight: bold; font-size: 13px;")
        doc_layout.addWidget(doc_hdr)

        self.doc_filter_combo = QComboBox()
        self.doc_filter_combo.addItem("All Documents", "ALL")
        self.doc_filter_combo.addItem("Flagged for Manual Review", "FLAGGED")
        self.doc_filter_combo.currentIndexChanged.connect(self._refresh_doc_list)
        doc_layout.addWidget(self.doc_filter_combo)

        self.doc_list_widget = QListWidget()
        self.doc_list_widget.currentRowChanged.connect(self._on_doc_selected)
        doc_layout.addWidget(self.doc_list_widget, 1)

        self.btn_redact_current = QPushButton("Redact Selected")
        self.btn_redact_current.setObjectName("PrimaryGreen")
        self.btn_redact_current.setEnabled(False)
        self.btn_redact_current.clicked.connect(self.redact_active_document)
        doc_layout.addWidget(self.btn_redact_current)

        self.btn_download_current = QPushButton("Download Redacted PDF")
        self.btn_download_current.setObjectName("PrimaryTeal")
        self.btn_download_current.setEnabled(False)
        self.btn_download_current.clicked.connect(self.download_active_document)
        doc_layout.addWidget(self.btn_download_current)

        self.btn_download_all = QPushButton("Download All Redacted (.zip)")
        self.btn_download_all.setEnabled(False)
        self.btn_download_all.clicked.connect(self.download_all_redacted)
        doc_layout.addWidget(self.btn_download_all)

        # Center: Document Canvas (Mouse wheel zoom + Fit)
        self.canvas = DocumentCanvas()

        # Right: Detection Review Panel
        self.review_panel = ReviewPanel()
        self.review_panel.setMinimumWidth(310)

        self.action_fit.triggered.connect(self.canvas.fit_to_window)
        self.action_show_boxes.toggled.connect(self.canvas.set_show_overlays)
        self.action_preview_redacted.toggled.connect(self._on_preview_redacted_toggled)
        self.action_draw_box.toggled.connect(self.canvas.set_draw_mode)

        self.canvas.detection_selected.connect(self._on_canvas_detection_selected)
        self.canvas.manual_box_created.connect(self._on_manual_box_created)
        self.review_panel.selection_changed.connect(self._on_panel_selection_changed)
        self.review_panel.detections_updated.connect(self._on_detections_updated)

        splitter.addWidget(doc_card)
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.review_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 1)

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(splitter)
        self.setCentralWidget(container)

    def _build_status_bar(self) -> None:
        status = QStatusBar()
        self.setStatusBar(status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setVisible(False)
        status.addPermanentWidget(self.progress_bar)

        report = check_offline_readiness()
        offline_badge = QLabel("  OFFLINE MODE ENFORCED  ")
        offline_badge.setStyleSheet(
            "background-color: #0F766E; color: white; font-weight: bold; border-radius: 3px; padding: 2px 6px;"
        )
        status.addPermanentWidget(offline_badge)

        if report.all_ready:
            status.showMessage("Ready — Upload one or more documents (scroll mouse wheel to zoom).")
        else:
            missing = [k for k, ok in report.to_dict().items() if not ok]
            status.showMessage(f"Missing local components: {', '.join(missing)}")

    # --- Multi-document upload & processing ---
    def open_documents_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Upload Documents for Offline PII Redaction",
            "",
            "Documents (*.pdf *.png *.jpg *.jpeg);;All Files (*.*)",
        )
        if paths:
            self.load_documents([Path(p) for p in paths])

    def load_documents(self, file_paths: List[Path]) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._close_all_sessions()
        self._documents.clear()
        self._active_doc_idx = -1
        self._refresh_doc_list()

        self.action_open.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)

        self._worker = BatchProcessingWorker(file_paths, self)
        self._worker.progress_changed.connect(self.statusBar().showMessage)
        self._worker.document_ready.connect(self._on_document_ready)
        self._worker.document_failed.connect(self._on_document_failed)
        self._worker.all_finished.connect(self._on_all_finished)
        self._worker.start()

    def _on_document_ready(
        self, _idx: int, session: DocumentSession, detections: List[DetectionItem], elapsed: float
    ) -> None:
        flagged = False
        reasons = []
        for p in session.pages:
            triage = compute_page_triage(p, detections)
            if triage.risk_level in ("MEDIUM", "HIGH"):
                flagged = True
                reasons.append(f"P{p.page_index + 1}: {triage.reason}")

        entry = DocumentEntry(
            session=session,
            detections=detections,
            processing_duration_sec=elapsed,
            is_flagged=flagged,
            triage_reason="; ".join(reasons) if reasons else "High confidence",
        )
        self._documents.append(entry)
        self._refresh_doc_list()
        if self._active_doc_idx == -1:
            self._select_document(0)

    def _on_document_failed(self, _idx: int, filename: str, error_msg: str) -> None:
        QMessageBox.warning(self, "Document Error", f"Failed to process {filename}:\n{error_msg}")

    def _on_all_finished(self) -> None:
        self.progress_bar.setVisible(False)
        self.action_open.setEnabled(True)
        self._update_nav_state()

    def set_session_data(
        self, session: DocumentSession, detections: List[DetectionItem]
    ) -> None:
        """Direct single-document setter (useful for synchronous testing)."""
        self._close_all_sessions()
        self._documents.clear()
        flagged = any(
            compute_page_triage(p, detections).risk_level in ("MEDIUM", "HIGH")
            for p in session.pages
        )
        self._documents.append(
            DocumentEntry(session=session, detections=detections, is_flagged=flagged)
        )
        self._refresh_doc_list()
        self._select_document(0)

    # --- Document list & selection ---
    def _visible_doc_indices(self) -> List[int]:
        mode = self.doc_filter_combo.currentData()
        if mode == "FLAGGED":
            return [i for i, d in enumerate(self._documents) if d.is_flagged]
        return list(range(len(self._documents)))

    def _refresh_doc_list(self) -> None:
        self.doc_list_widget.blockSignals(True)
        self.doc_list_widget.clear()
        selected_row = -1
        for row, doc_idx in enumerate(self._visible_doc_indices()):
            entry = self._documents[doc_idx]
            flag_tag = "[FLAGGED]" if entry.is_flagged else "[OK]"
            red_tag = " [REDACTED]" if entry.redacted_pdf_path else ""
            label = f"{flag_tag} {entry.session.source_path.name} ({len(entry.detections)}){red_tag}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, doc_idx)
            if entry.triage_reason:
                item.setToolTip(entry.triage_reason)
            self.doc_list_widget.addItem(item)
            if doc_idx == self._active_doc_idx:
                selected_row = row
        if selected_row >= 0:
            self.doc_list_widget.setCurrentRow(selected_row)
        self.doc_list_widget.blockSignals(False)

    def _on_doc_selected(self, row: int) -> None:
        if row < 0:
            return
        item = self.doc_list_widget.item(row)
        if item is not None:
            self._select_document(int(item.data(Qt.UserRole)))

    def _select_document(self, doc_idx: int) -> None:
        if doc_idx < 0 or doc_idx >= len(self._documents):
            return
        self._active_doc_idx = doc_idx
        self._current_page_idx = 0
        entry = self._documents[doc_idx]
        self._selected_detection_id = (
            entry.detections[0].detection_id if entry.detections else None
        )
        self.action_draw_box.setEnabled(True)
        self.review_panel.set_detections(entry.detections)
        self._render_current_page(fit_view=True)
        self._update_nav_state()

    @property
    def _active_entry(self) -> Optional[DocumentEntry]:
        if 0 <= self._active_doc_idx < len(self._documents):
            return self._documents[self._active_doc_idx]
        return None

    # --- Rendering & navigation ---
    def _on_preview_redacted_toggled(self, enabled: bool) -> None:
        self.canvas.set_preview_redacted(enabled)
        self._render_current_page(fit_view=False)

    def _render_current_page(self, fit_view: bool = False) -> None:
        entry = self._active_entry
        if entry is None or not entry.session.pages:
            self.canvas.display_page(None, [])
            return
        page = entry.session.pages[self._current_page_idx]
        override_bytes = None
        if self.action_preview_redacted.isChecked():
            override_bytes = entry.redacted_page_bytes.get(page.page_index)

        self.canvas.display_page(
            page,
            entry.detections,
            selected_id=self._selected_detection_id,
            fit_view=fit_view,
            override_image_bytes=override_bytes,
        )
        triage = compute_page_triage(page, entry.detections)
        mode_tag = " [REDACTED VIEW]" if self.action_preview_redacted.isChecked() else ""
        self.statusBar().showMessage(
            f"{entry.session.source_path.name}{mode_tag} — Page {page.page_index + 1} "
            f"Triage: {triage.risk_level} ({triage.reason})"
        )

    def _update_nav_state(self) -> None:
        entry = self._active_entry
        has_docs = len(self._documents) > 0
        any_redacted = any(d.redacted_pdf_path is not None for d in self._documents)

        self.action_redact_all.setEnabled(has_docs)
        self.action_download_all.setEnabled(any_redacted)
        self.btn_download_all.setEnabled(any_redacted)

        if entry is None:
            self.page_indicator.setText(" Page 0 / 0 ")
            self.action_prev_page.setEnabled(False)
            self.action_next_page.setEnabled(False)
            self.btn_redact_current.setEnabled(False)
            self.btn_download_current.setEnabled(False)
            return

        total = len(entry.session.pages)
        self.page_indicator.setText(f" Page {self._current_page_idx + 1} / {total} ")
        self.action_prev_page.setEnabled(self._current_page_idx > 0)
        self.action_next_page.setEnabled(self._current_page_idx < total - 1)
        self.btn_redact_current.setEnabled(True)
        self.btn_download_current.setEnabled(entry.redacted_pdf_path is not None)

    def prev_page(self) -> None:
        entry = self._active_entry
        if entry and self._current_page_idx > 0:
            self._current_page_idx -= 1
            self._render_current_page(fit_view=True)
            self._update_nav_state()

    def next_page(self) -> None:
        entry = self._active_entry
        if entry and self._current_page_idx < len(entry.session.pages) - 1:
            self._current_page_idx += 1
            self._render_current_page(fit_view=True)
            self._update_nav_state()

    # --- Review & Manual Drawing ---
    def _on_canvas_detection_selected(self, detection_id: str) -> None:
        self._selected_detection_id = detection_id
        self.review_panel.select_detection(detection_id)
        self._render_current_page(fit_view=False)

    def _on_panel_selection_changed(self, detection_id: str) -> None:
        entry = self._active_entry
        if entry is None:
            return
        self._selected_detection_id = detection_id
        for d in entry.detections:
            if d.detection_id == detection_id and d.page_index != self._current_page_idx:
                self._current_page_idx = d.page_index
                self._update_nav_state()
                self._render_current_page(fit_view=True)
                return
        self._render_current_page(fit_view=False)

    def _on_manual_box_created(self, det: DetectionItem) -> None:
        entry = self._active_entry
        if entry is None:
            return
        entry.detections.append(det)
        self._selected_detection_id = det.detection_id
        self.review_panel.set_detections(entry.detections)
        self.review_panel.select_detection(det.detection_id)
        self._render_current_page(fit_view=False)
        self._refresh_doc_list()
        self._update_nav_state()

    def _on_detections_updated(self) -> None:
        self._render_current_page(fit_view=False)
        self._update_nav_state()

    # --- Redaction & Downloads ---
    def _redact_entry(self, entry: DocumentEntry) -> bool:
        from app.core.redactor import redact_document
        from app.core.verifier import verify_redacted_pdf

        # Any detection not explicitly REJECTED is approved for redaction
        for d in entry.detections:
            if d.status in (ReviewStatus.PENDING, ReviewStatus.EDITED):
                d.status = ReviewStatus.APPROVED

        out_name = f"{entry.session.source_path.stem}_sanitized.pdf"
        staged_path = Path(self._redacted_staging_dir.name) / f"{entry.session.document_id[:8]}_{out_name}"
        redact_document(entry.session, entry.detections, staged_path)
        report = verify_redacted_pdf(staged_path, entry.detections)
        entry.redacted_pdf_path = staged_path
        entry.leakage_passed = report.passed

        import fitz
        from app.config import RENDER_DPI

        entry.redacted_page_bytes.clear()
        with fitz.open(str(staged_path)) as red_doc:
            for p_idx in range(len(red_doc)):
                entry.redacted_page_bytes[p_idx] = red_doc[p_idx].get_pixmap(
                    dpi=RENDER_DPI, alpha=False
                ).tobytes("png")

        cat_counts: Dict[str, int] = {}
        for d in entry.detections:
            cat_counts[d.category.value] = cat_counts.get(d.category.value, 0) + 1

        record = AuditRecord(
            document_id=entry.session.document_id,
            document_sha256=entry.session.source_sha256,
            page_count=len(entry.session.pages),
            detected_count=len(entry.detections),
            approved_count=sum(1 for d in entry.detections if d.status == ReviewStatus.APPROVED),
            rejected_count=sum(1 for d in entry.detections if d.status == ReviewStatus.REJECTED),
            categories_detected=cat_counts,
            processing_duration_sec=entry.processing_duration_sec,
            export_status="SUCCESS" if report.passed else "WARNING",
            leakage_check_passed=report.passed,
        )
        self._audit_db.log_record(record)
        return report.passed

    def redact_active_document(self) -> None:
        entry = self._active_entry
        if entry is None:
            return
        passed = self._redact_entry(entry)
        self.review_panel.set_detections(entry.detections)
        self._refresh_doc_list()
        self.action_preview_redacted.setChecked(True)
        self._render_current_page(fit_view=False)
        self._update_nav_state()
        status_txt = "VERIFIED (Zero Leakage)" if passed else "WARNING"
        self.statusBar().showMessage(
            f"Redacted {entry.session.source_path.name} — {status_txt}. Ready to download."
        )

    def redact_all_documents(self) -> None:
        if not self._documents:
            return
        all_passed = True
        for entry in self._documents:
            if not self._redact_entry(entry):
                all_passed = False
        if self._active_entry is not None:
            self.review_panel.set_detections(self._active_entry.detections)
        self._refresh_doc_list()
        self.action_preview_redacted.setChecked(True)
        self._render_current_page(fit_view=False)
        self._update_nav_state()
        QMessageBox.information(
            self,
            "Redaction Complete",
            f"Redacted {len(self._documents)} document(s).\n"
            f"Security Leakage Verification: {'ALL PASSED' if all_passed else 'WARNINGS FOUND'}.\n\n"
            "Use 'Download Redacted PDF' for individual files or 'Download All (.zip)' for all files.",
        )

    def download_active_document(self) -> None:
        entry = self._active_entry
        if entry is None or entry.redacted_pdf_path is None:
            return
        default_name = f"{entry.session.source_path.stem}_sanitized.pdf"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Download Redacted PDF",
            str(entry.session.source_path.parent / default_name),
            "PDF Files (*.pdf)",
        )
        if dest:
            shutil.copy2(entry.redacted_pdf_path, dest)
            self.statusBar().showMessage(f"Downloaded: {dest}")

    def download_all_redacted(self) -> None:
        redacted_entries = [d for d in self._documents if d.redacted_pdf_path is not None]
        if not redacted_entries:
            return
        default_zip = redacted_entries[0].session.source_path.parent / "redacted_documents.zip"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Download All Redacted Documents",
            str(default_zip),
            "ZIP Archive (*.zip)",
        )
        if not dest:
            return
        self.write_redacted_zip(Path(dest))
        self.statusBar().showMessage(f"Downloaded {len(redacted_entries)} redacted PDF(s) to {dest}")

    def write_redacted_zip(self, zip_path: Path) -> Path:
        """Package all redacted PDFs into a single ZIP archive."""
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for entry in self._documents:
                if entry.redacted_pdf_path and entry.redacted_pdf_path.is_file():
                    arcname = f"{entry.session.source_path.stem}_sanitized.pdf"
                    zf.write(entry.redacted_pdf_path, arcname=arcname)
        return zip_path

    def _on_audit_clicked(self) -> None:
        from app.ui.audit_dialog import AuditHistoryDialog

        dlg = AuditHistoryDialog(self._audit_db, self)
        dlg.exec()

    def _close_all_sessions(self) -> None:
        for entry in self._documents:
            entry.session.close()

    def closeEvent(self, event) -> None:
        self._close_all_sessions()
        self._redacted_staging_dir.cleanup()
        super().closeEvent(event)
