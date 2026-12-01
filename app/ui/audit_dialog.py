"""PySide6 Audit History dialog displaying privacy-safe SQLite records (Phase 9)."""

from __future__ import annotations

import json

from PySide6.QtWidgets import (
    QDialog,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.storage.database import AuditDatabase


class AuditHistoryDialog(QDialog):
    """Modal viewer for local privacy-safe redaction audit records."""

    def __init__(self, db: AuditDatabase, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Offline Audit History (Privacy-Safe)")
        self.resize(980, 460)
        self._db = db
        self._build_ui()
        self._load_records()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                "Timestamp (UTC)",
                "Document ID",
                "SHA-256 (Prefix)",
                "Pages",
                "Detected",
                "Approved",
                "Rejected",
                "Categories",
                "Leakage Check",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    def _load_records(self) -> None:
        records = self._db.list_records()
        self.table.setRowCount(len(records))
        for row, rec in enumerate(records):
            values = [
                rec.timestamp_utc[:19].replace("T", " "),
                rec.document_id[:12] + "...",
                rec.document_sha256[:12] + "...",
                str(rec.page_count),
                str(rec.detected_count),
                str(rec.approved_count),
                str(rec.rejected_count),
                json.dumps(rec.categories_detected),
                "PASSED" if rec.leakage_check_passed else "FAILED",
            ]
            for col, val in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(val))
