"""Human-in-the-loop verification panel for reviewing, editing, and approving detections."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.schemas import DetectionItem, DetectionMethod, PIICategory, ReviewStatus


class ReviewPanel(QWidget):
    """Sidebar panel for filtering, inspecting, approving, rejecting, and editing PII detections."""

    selection_changed = Signal(str)       # detection_id
    detections_updated = Signal()         # emitted whenever status/category/list changes

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._detections: List[DetectionItem] = []
        self._selected_id: Optional[str] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        title = QLabel("Detection Review Panel")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        self.summary_label = QLabel("No document loaded.")
        self.summary_label.setStyleSheet("color: #475569; font-size: 11px;")
        layout.addWidget(self.summary_label)

        # Filters
        filter_row = QHBoxLayout()
        self.category_filter = QComboBox()
        self.category_filter.addItem("All Categories", None)
        for cat in PIICategory:
            self.category_filter.addItem(cat.value, cat)
        self.category_filter.currentIndexChanged.connect(self._refresh_list)

        self.status_filter = QComboBox()
        self.status_filter.addItem("All Statuses", None)
        for st in ReviewStatus:
            self.status_filter.addItem(st.value, st)
        self.status_filter.addItem("Priority Review (<85%)", "LOW_CONF")
        self.status_filter.currentIndexChanged.connect(self._refresh_list)

        filter_row.addWidget(self.category_filter)
        filter_row.addWidget(self.status_filter)
        layout.addLayout(filter_row)

        # Bulk actions
        bulk_row = QHBoxLayout()
        self.btn_approve_all = QPushButton("Approve Visible")
        self.btn_reject_all = QPushButton("Reject Visible")
        self.btn_approve_all.clicked.connect(lambda: self._bulk_set_status(ReviewStatus.APPROVED))
        self.btn_reject_all.clicked.connect(lambda: self._bulk_set_status(ReviewStatus.REJECTED))
        bulk_row.addWidget(self.btn_approve_all)
        bulk_row.addWidget(self.btn_reject_all)
        layout.addLayout(bulk_row)

        # Detections list
        self.list_widget = QListWidget()
        self.list_widget.currentItemChanged.connect(self._on_list_item_changed)
        layout.addWidget(self.list_widget, 1)

        # Selected item details & actions
        detail_frame = QFrame()
        detail_frame.setFrameShape(QFrame.StyledPanel)
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setSpacing(4)

        self.detail_info = QLabel("Select a detection to inspect.")
        self.detail_info.setWordWrap(True)
        self.detail_info.setStyleSheet("font-size: 11px;")
        detail_layout.addWidget(self.detail_info)

        edit_row = QHBoxLayout()
        edit_row.addWidget(QLabel("Category:"))
        self.edit_category_combo = QComboBox()
        for cat in PIICategory:
            self.edit_category_combo.addItem(cat.value, cat)
        self.edit_category_combo.currentIndexChanged.connect(self._on_category_edited)
        edit_row.addWidget(self.edit_category_combo, 1)
        detail_layout.addLayout(edit_row)

        action_row = QHBoxLayout()
        self.btn_approve = QPushButton("Approve")
        self.btn_approve.setStyleSheet("background-color: #16A34A; color: white; font-weight: bold;")
        self.btn_reject = QPushButton("Reject")
        self.btn_reject.setStyleSheet("background-color: #DC2626; color: white; font-weight: bold;")
        self.btn_remove = QPushButton("Remove")

        self.btn_approve.clicked.connect(lambda: self._set_current_status(ReviewStatus.APPROVED))
        self.btn_reject.clicked.connect(lambda: self._set_current_status(ReviewStatus.REJECTED))
        self.btn_remove.clicked.connect(self._remove_current)

        action_row.addWidget(self.btn_approve)
        action_row.addWidget(self.btn_reject)
        action_row.addWidget(self.btn_remove)
        detail_layout.addLayout(action_row)

        layout.addWidget(detail_frame)
        self._update_detail_controls(None)

    def set_detections(self, detections: List[DetectionItem]) -> None:
        self._detections = detections
        self._selected_id = detections[0].detection_id if detections else None
        self._refresh_list()

    def select_detection(self, detection_id: str) -> None:
        self._selected_id = detection_id
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.data(Qt.UserRole) == detection_id:
                self.list_widget.setCurrentRow(i)
                break
        self._update_detail_controls(self._get_by_id(detection_id))

    def _get_by_id(self, detection_id: Optional[str]) -> Optional[DetectionItem]:
        if not detection_id:
            return None
        for d in self._detections:
            if d.detection_id == detection_id:
                return d
        return None

    def _visible_detections(self) -> List[DetectionItem]:
        cat_filter = self.category_filter.currentData()
        status_filter = self.status_filter.currentData()
        items = []
        for d in self._detections:
            if cat_filter is not None and d.category != cat_filter:
                continue
            if status_filter == "LOW_CONF":
                if d.confidence >= 0.85:
                    continue
            elif status_filter is not None and d.status != status_filter:
                continue
            items.append(d)
        return items

    def _refresh_list(self) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.clear()

        pending = sum(1 for d in self._detections if d.status == ReviewStatus.PENDING)
        approved = sum(1 for d in self._detections if d.status == ReviewStatus.APPROVED)
        rejected = sum(1 for d in self._detections if d.status == ReviewStatus.REJECTED)
        self.summary_label.setText(
            f"Total: {len(self._detections)} | Pending: {pending} | Approved: {approved} | Rejected: {rejected}"
        )

        selected_row = -1
        for idx, det in enumerate(self._visible_detections()):
            label = (
                f"[P{det.page_index + 1}] {det.category.value} | "
                f"{det.preview_text} ({det.confidence:.0%}) [{det.status.value}]"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, det.detection_id)
            self.list_widget.addItem(item)
            if det.detection_id == self._selected_id:
                selected_row = idx

        if selected_row >= 0:
            self.list_widget.setCurrentRow(selected_row)
        self.list_widget.blockSignals(False)
        self._update_detail_controls(self._get_by_id(self._selected_id))

    def _on_list_item_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            self._selected_id = None
            self._update_detail_controls(None)
            return
        det_id = current.data(Qt.UserRole)
        self._selected_id = det_id
        self._update_detail_controls(self._get_by_id(det_id))
        self.selection_changed.emit(det_id)

    def _update_detail_controls(self, det: Optional[DetectionItem]) -> None:
        enabled = det is not None
        self.edit_category_combo.setEnabled(enabled)
        self.btn_approve.setEnabled(enabled)
        self.btn_reject.setEnabled(enabled)
        self.btn_remove.setEnabled(enabled and det.method == DetectionMethod.MANUAL)

        if det is None:
            self.detail_info.setText("Select a detection to inspect.")
            return

        self.edit_category_combo.blockSignals(True)
        idx = self.edit_category_combo.findData(det.category)
        if idx >= 0:
            self.edit_category_combo.setCurrentIndex(idx)
        self.edit_category_combo.blockSignals(False)

        self.detail_info.setText(
            f"<b>Page:</b> {det.page_index + 1} | <b>Preview:</b> {det.preview_text}<br>"
            f"<b>Method:</b> {det.method.value} | <b>Confidence:</b> {det.confidence:.2f}<br>"
            f"<b>Status:</b> {det.status.value}<br>"
            f"<b>Rationale:</b> {det.rationale}"
        )

    def _set_current_status(self, status: ReviewStatus) -> None:
        det = self._get_by_id(self._selected_id)
        if det is None:
            return
        det.status = status
        self._refresh_list()
        self.detections_updated.emit()

    def _on_category_edited(self) -> None:
        det = self._get_by_id(self._selected_id)
        new_cat = self.edit_category_combo.currentData()
        if det is None or new_cat is None or det.category == new_cat:
            return
        det.category = new_cat
        if det.status == ReviewStatus.PENDING:
            det.status = ReviewStatus.EDITED
        self._refresh_list()
        self.detections_updated.emit()

    def _remove_current(self) -> None:
        if not self._selected_id:
            return
        for i, d in enumerate(self._detections):
            if d.detection_id == self._selected_id:
                self._detections.pop(i)
                break
        self._selected_id = self._detections[0].detection_id if self._detections else None
        self._refresh_list()
        self.detections_updated.emit()

    def _bulk_set_status(self, status: ReviewStatus) -> None:
        for det in self._visible_detections():
            det.status = status
        self._refresh_list()
        self.detections_updated.emit()
