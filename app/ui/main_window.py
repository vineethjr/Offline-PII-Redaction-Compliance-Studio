"""PySide6 main application window integrating DocumentCanvas, ReviewPanel, and Worker (Phase 7)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStatusBar,
    QToolBar,
    QWidget,
)

from app import __version__
from app.core.ingestion import DocumentSession
from app.core.offline_guard import check_offline_readiness
from app.schemas import DetectionItem, ReviewStatus
from app.ui.document_canvas import DocumentCanvas
from app.ui.review_panel import ReviewPanel
from app.ui.worker import ProcessingWorker


class MainWindow(QMainWindow):
    """Primary desktop interface for the Privacy-First Offline PII Redaction Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            f"Privacy-First Offline PII Redaction Studio v{__version__}"
        )
        self.resize(1320, 840)

        self._session: Optional[DocumentSession] = None
        self._detections: List[DetectionItem] = []
        self._current_page_idx: int = 0
        self._selected_detection_id: Optional[str] = None
        self._processing_duration_sec: float = 0.0
        self._worker: Optional[ProcessingWorker] = None

        from app.storage.database import AuditDatabase

        self._audit_db = AuditDatabase()

        self._build_toolbar()
        self._build_central_workspace()
        self._build_status_bar()
        self._update_nav_state()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main Controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.action_open = QAction("Open Document", self)
        self.action_open.setShortcut("Ctrl+O")
        self.action_open.triggered.connect(self.open_document_dialog)
        toolbar.addAction(self.action_open)

        toolbar.addSeparator()

        self.action_prev_page = QAction("◀ Prev", self)
        self.action_prev_page.triggered.connect(self.prev_page)
        toolbar.addAction(self.action_prev_page)

        self.page_indicator = QLabel(" Page 0 / 0 ")
        self.page_indicator.setStyleSheet("padding: 0 6px; font-weight: bold;")
        toolbar.addWidget(self.page_indicator)

        self.action_next_page = QAction("Next ▶", self)
        self.action_next_page.triggered.connect(self.next_page)
        toolbar.addAction(self.action_next_page)

        toolbar.addSeparator()

        self.action_zoom_out = QAction("Zoom -", self)
        self.action_fit = QAction("Fit", self)
        self.action_zoom_in = QAction("Zoom +", self)
        toolbar.addAction(self.action_zoom_out)
        toolbar.addAction(self.action_fit)
        toolbar.addAction(self.action_zoom_in)

        toolbar.addSeparator()

        self.action_draw_box = QAction("Draw Manual Box", self)
        self.action_draw_box.setCheckable(True)
        self.action_draw_box.setEnabled(False)
        toolbar.addAction(self.action_draw_box)

        toolbar.addSeparator()

        self.action_export = QAction("Export Sanitized PDF", self)
        self.action_export.setEnabled(False)
        self.action_export.triggered.connect(self._on_export_clicked)
        toolbar.addAction(self.action_export)

        self.action_audit = QAction("Audit History", self)
        self.action_audit.triggered.connect(self._on_audit_clicked)
        toolbar.addAction(self.action_audit)

    def _build_central_workspace(self) -> None:
        splitter = QSplitter(Qt.Horizontal)

        self.canvas = DocumentCanvas()
        self.review_panel = ReviewPanel()
        self.review_panel.setMinimumWidth(340)

        # Wire zoom & draw controls
        self.action_zoom_in.triggered.connect(self.canvas.zoom_in)
        self.action_zoom_out.triggered.connect(self.canvas.zoom_out)
        self.action_fit.triggered.connect(self.canvas.fit_to_window)
        self.action_draw_box.toggled.connect(self.canvas.set_draw_mode)

        # Wire bidirectional canvas <-> review panel sync
        self.canvas.detection_selected.connect(self._on_canvas_detection_selected)
        self.canvas.manual_box_created.connect(self._on_manual_box_created)
        self.review_panel.selection_changed.connect(self._on_panel_selection_changed)
        self.review_panel.detections_updated.connect(self._on_detections_updated)

        splitter.addWidget(self.canvas)
        splitter.addWidget(self.review_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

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
            status.showMessage("All local OCR, NLP, CV, and PDF engines are ready.")
        else:
            missing = [k for k, ok in report.to_dict().items() if not ok]
            status.showMessage(
                f"Setup incomplete — missing local components: {', '.join(missing)}"
            )

    def open_document_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Document for Offline PII Review",
            "",
            "Documents (*.pdf *.png *.jpg *.jpeg);;All Files (*.*)",
        )
        if file_path:
            self.load_document(Path(file_path))

    def load_document(self, file_path: Path) -> None:
        """Start background ingestion and multi-modal PII detection."""
        if self._worker is not None and self._worker.isRunning():
            return
        self._close_active_session()

        self.action_open.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)

        self._worker = ProcessingWorker(file_path, self)
        self._worker.progress_changed.connect(self.statusBar().showMessage)
        self._worker.finished_ok.connect(self._on_processing_finished)
        self._worker.failed.connect(self._on_processing_failed)
        self._worker.start()

    def _on_processing_finished(
        self, session: DocumentSession, detections: List[DetectionItem], elapsed: float
    ) -> None:
        self._session = session
        self._detections = detections
        self._current_page_idx = 0
        self._selected_detection_id = detections[0].detection_id if detections else None
        self._processing_duration_sec = elapsed

        self.progress_bar.setVisible(False)
        self.action_open.setEnabled(True)
        self.action_draw_box.setEnabled(True)

        self.review_panel.set_detections(self._detections)
        self._render_current_page(fit_view=True)
        self._update_nav_state()

    def _on_processing_failed(self, error_msg: str) -> None:
        self.progress_bar.setVisible(False)
        self.action_open.setEnabled(True)
        QMessageBox.critical(self, "Processing Error", error_msg)

    def set_session_data(
        self, session: DocumentSession, detections: List[DetectionItem]
    ) -> None:
        """Direct setter (useful for synchronous testing or pre-loaded sessions)."""
        self._close_active_session()
        self._session = session
        self._detections = detections
        self._current_page_idx = 0
        self._selected_detection_id = detections[0].detection_id if detections else None
        self.action_draw_box.setEnabled(True)
        self.review_panel.set_detections(self._detections)
        self._render_current_page(fit_view=True)
        self._update_nav_state()

    def _render_current_page(self, fit_view: bool = False) -> None:
        if self._session is None or not self._session.pages:
            self.canvas.display_page(None, [])
            return
        page = self._session.pages[self._current_page_idx]
        self.canvas.display_page(
            page,
            self._detections,
            selected_id=self._selected_detection_id,
            fit_view=fit_view,
        )
        from app.core.triage import compute_page_triage

        triage = compute_page_triage(page, self._detections)
        self.statusBar().showMessage(
            f"Page {page.page_index + 1} Triage Risk: {triage.risk_level} — {triage.reason}"
        )

    def _update_nav_state(self) -> None:
        total = len(self._session.pages) if self._session else 0
        if total == 0:
            self.page_indicator.setText(" Page 0 / 0 ")
            self.action_prev_page.setEnabled(False)
            self.action_next_page.setEnabled(False)
            self.action_export.setEnabled(False)
            return

        self.page_indicator.setText(f" Page {self._current_page_idx + 1} / {total} ")
        self.action_prev_page.setEnabled(self._current_page_idx > 0)
        self.action_next_page.setEnabled(self._current_page_idx < total - 1)
        has_approved = any(d.status == ReviewStatus.APPROVED for d in self._detections)
        self.action_export.setEnabled(has_approved)

    def prev_page(self) -> None:
        if self._session and self._current_page_idx > 0:
            self._current_page_idx -= 1
            self._render_current_page(fit_view=True)
            self._update_nav_state()

    def next_page(self) -> None:
        if self._session and self._current_page_idx < len(self._session.pages) - 1:
            self._current_page_idx += 1
            self._render_current_page(fit_view=True)
            self._update_nav_state()

    def _on_canvas_detection_selected(self, detection_id: str) -> None:
        self._selected_detection_id = detection_id
        self.review_panel.select_detection(detection_id)
        self._render_current_page(fit_view=False)

    def _on_panel_selection_changed(self, detection_id: str) -> None:
        self._selected_detection_id = detection_id
        for d in self._detections:
            if d.detection_id == detection_id and d.page_index != self._current_page_idx:
                self._current_page_idx = d.page_index
                self._update_nav_state()
                self._render_current_page(fit_view=True)
                return
        self._render_current_page(fit_view=False)

    def _on_manual_box_created(self, det: DetectionItem) -> None:
        self._detections.append(det)
        self._selected_detection_id = det.detection_id
        self.review_panel.set_detections(self._detections)
        self.review_panel.select_detection(det.detection_id)
        self._render_current_page(fit_view=False)
        self._update_nav_state()

    def _on_detections_updated(self) -> None:
        self._render_current_page(fit_view=False)
        self._update_nav_state()

    def _on_export_clicked(self) -> None:
        if self._session is None:
            return
        default_name = f"{self._session.source_path.stem}_sanitized.pdf"
        out_file, _ = QFileDialog.getSaveFileName(
            self,
            "Export Sanitized PDF",
            str(self._session.source_path.parent / default_name),
            "PDF Files (*.pdf)",
        )
        if not out_file:
            return

        from app.core.redactor import redact_document
        from app.core.verifier import verify_redacted_pdf
        from app.schemas import AuditRecord
        from app.storage.report_export import export_summary_pdf

        try:
            saved_path = redact_document(self._session, self._detections, out_file)
            report = verify_redacted_pdf(saved_path, self._detections)

            cat_counts = {}
            for d in self._detections:
                cat_counts[d.category.value] = cat_counts.get(d.category.value, 0) + 1

            record = AuditRecord(
                document_id=self._session.document_id,
                document_sha256=self._session.source_sha256,
                page_count=len(self._session.pages),
                detected_count=len(self._detections),
                approved_count=sum(1 for d in self._detections if d.status == ReviewStatus.APPROVED),
                rejected_count=sum(1 for d in self._detections if d.status == ReviewStatus.REJECTED),
                categories_detected=cat_counts,
                processing_duration_sec=self._processing_duration_sec,
                export_status="SUCCESS" if report.passed else "WARNING",
                leakage_check_passed=report.passed,
            )
            self._audit_db.log_record(record)
            summary_path = saved_path.with_name(f"{saved_path.stem}_summary.pdf")
            export_summary_pdf(record, report, summary_path)

            if report.passed:
                QMessageBox.information(
                    self,
                    "Sanitized PDF Exported",
                    f"Sanitized PDF:\n{saved_path}\n\n"
                    f"Compliance Summary:\n{summary_path}\n\n"
                    f"Post-Redaction Security Check: PASSED ({report.checks_run} checks).",
                )
            else:
                QMessageBox.warning(
                    self,
                    "Security Verification Warning",
                    f"Exported to:\n{saved_path}\n\n"
                    "Potential leakage detected:\n- " + "\n- ".join(report.failures),
                )
            self.statusBar().showMessage(
                f"Exported sanitized PDF ({'VERIFIED' if report.passed else 'WARNING'})."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _on_audit_clicked(self) -> None:
        from app.ui.audit_dialog import AuditHistoryDialog

        dlg = AuditHistoryDialog(self._audit_db, self)
        dlg.exec()

    def _close_active_session(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def closeEvent(self, event) -> None:
        self._close_active_session()
        super().closeEvent(event)
