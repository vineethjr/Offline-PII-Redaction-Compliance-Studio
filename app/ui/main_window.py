"""PySide6 main application window skeleton (Phase 2)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app import __version__
from app.core.offline_guard import check_offline_readiness


class MainWindow(QMainWindow):
    """Primary desktop interface for the Privacy-First Offline PII Redaction Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            f"Privacy-First Offline PII Redaction Studio v{__version__}"
        )
        self.resize(1280, 800)
        self._build_toolbar()
        self._build_central_workspace()
        self._build_status_bar()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Main Controls")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.action_open = QAction("Open Document", self)
        self.action_detect = QAction("Run PII Detection", self)
        self.action_export = QAction("Export Sanitized PDF", self)
        self.action_audit = QAction("Audit History", self)

        # Wired in Phases 7-9
        self.action_detect.setEnabled(False)
        self.action_export.setEnabled(False)

        toolbar.addAction(self.action_open)
        toolbar.addAction(self.action_detect)
        toolbar.addAction(self.action_export)
        toolbar.addSeparator()
        toolbar.addAction(self.action_audit)

    def _build_central_workspace(self) -> None:
        splitter = QSplitter(Qt.Horizontal)

        # Left: Document Viewer Placeholder
        viewer_frame = QFrame()
        viewer_frame.setFrameShape(QFrame.StyledPanel)
        viewer_layout = QVBoxLayout(viewer_frame)
        viewer_label = QLabel(
            "Document Viewer Canvas\n\n(Interactive QGraphicsView + Bounding-Box Overlays — Phase 7)"
        )
        viewer_label.setAlignment(Qt.AlignCenter)
        viewer_label.setStyleSheet("color: #64748B; font-size: 14px;")
        viewer_layout.addWidget(viewer_label)

        # Right: Detection Review Panel Placeholder
        review_frame = QFrame()
        review_frame.setFrameShape(QFrame.StyledPanel)
        review_frame.setMinimumWidth(320)
        review_layout = QVBoxLayout(review_frame)
        review_title = QLabel("Detection Review Panel")
        review_title.setStyleSheet("font-weight: bold; font-size: 14px; padding: 6px;")
        review_hint = QLabel(
            "Detected PII items, confidence scores, rationale,\n"
            "and Approve / Reject / Edit controls will appear here."
        )
        review_hint.setAlignment(Qt.AlignCenter)
        review_hint.setStyleSheet("color: #64748B; font-size: 12px;")
        review_layout.addWidget(review_title)
        review_layout.addWidget(review_hint, 1)

        splitter.addWidget(viewer_frame)
        splitter.addWidget(review_frame)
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
