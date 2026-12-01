"""Interactive QGraphicsView document viewer with bounding-box overlays and manual drawing."""

from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from app.config import CATEGORY_COLORS
from app.schemas import (
    DetectionItem,
    DetectionMethod,
    NormalizedBBox,
    PIICategory,
    PageData,
    ReviewStatus,
)


class _OverlayBoxItem(QGraphicsRectItem):
    """Clickable bounding-box overlay representing a single DetectionItem."""

    def __init__(
        self,
        rect: QRectF,
        detection: DetectionItem,
        is_selected: bool,
        on_click,
    ) -> None:
        super().__init__(rect)
        self.detection_id = detection.detection_id
        self._on_click = on_click
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.setCursor(Qt.PointingHandCursor)

        base_hex = CATEGORY_COLORS.get(detection.category, "#DC2626")
        color = QColor(base_hex)

        if detection.status == ReviewStatus.REJECTED:
            pen = QPen(QColor("#94A3B8"), 1.5, Qt.DashLine)
            fill = QColor(148, 163, 184, 25)
        elif detection.status == ReviewStatus.APPROVED:
            pen = QPen(color, 3.0 if is_selected else 2.2, Qt.SolidLine)
            fill = QColor(color.red(), color.green(), color.blue(), 85 if is_selected else 60)
        else:
            pen = QPen(color, 2.8 if is_selected else 1.8, Qt.DashDotLine if not is_selected else Qt.SolidLine)
            fill = QColor(color.red(), color.green(), color.blue(), 65 if is_selected else 35)

        if is_selected:
            pen.setWidthF(3.2)

        self.setPen(pen)
        self.setBrush(QBrush(fill))

        tag = f"{detection.category.value}"
        if detection.status == ReviewStatus.APPROVED:
            tag += " [✓]"
        elif detection.status == ReviewStatus.REJECTED:
            tag += " [✗]"

        label = QGraphicsSimpleTextItem(tag, self)
        label.setFont(QFont("Segoe UI", 8, QFont.Bold))
        label.setBrush(QBrush(QColor("#FFFFFF")))
        label.setPos(rect.x() + 2, max(0.0, rect.y() - 15))

        bg_rect = label.boundingRect()
        bg = QGraphicsRectItem(
            rect.x(),
            max(0.0, rect.y() - 16),
            bg_rect.width() + 6,
            bg_rect.height() + 2,
            self,
        )
        bg.setPen(Qt.NoPen)
        bg.setBrush(QBrush(QColor("#64748B") if detection.status == ReviewStatus.REJECTED else color))
        bg.setZValue(1)
        label.setZValue(2)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._on_click(self.detection_id)
        super().mousePressEvent(event)


class DocumentCanvas(QGraphicsView):
    """Zoomable, pannable document viewer with interactive PII overlays and manual drawing."""

    detection_selected = Signal(str)
    manual_box_created = Signal(object)  # DetectionItem

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        self._current_page: Optional[PageData] = None
        self._detections: List[DetectionItem] = []
        self._selected_id: Optional[str] = None
        self._show_overlays: bool = True
        self._preview_redacted: bool = False
        self._draw_mode: bool = False
        self._drag_start: Optional[QPointF] = None
        self._temp_rect_item: Optional[QGraphicsRectItem] = None
        self._overlay_items: Dict[str, _OverlayBoxItem] = {}

    def set_show_overlays(self, visible: bool) -> None:
        self._show_overlays = visible
        self.display_page(
            self._current_page,
            self._detections,
            selected_id=self._selected_id,
            fit_view=False,
        )

    def set_preview_redacted(self, enabled: bool) -> None:
        self._preview_redacted = enabled
        self.display_page(
            self._current_page,
            self._detections,
            selected_id=self._selected_id,
            fit_view=False,
        )

    def set_draw_mode(self, enabled: bool) -> None:
        self._draw_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.NoDrag)
            self.viewport().setCursor(Qt.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.viewport().unsetCursor()

    def display_page(
        self,
        page: Optional[PageData],
        detections: List[DetectionItem],
        selected_id: Optional[str] = None,
        fit_view: bool = False,
        override_image_bytes: Optional[bytes] = None,
    ) -> None:
        self._current_page = page
        self._detections = detections
        self._selected_id = selected_id
        self._scene.clear()
        self._overlay_items.clear()

        if page is None or (not override_image_bytes and not page.image_bytes and not page.image_path):
            return

        pixmap = QPixmap()
        if override_image_bytes:
            pixmap.loadFromData(override_image_bytes)
        elif page.image_bytes:
            pixmap.loadFromData(page.image_bytes)
        elif page.image_path:
            pixmap.load(page.image_path)
        if pixmap.isNull():
            return

        self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())

        if self._preview_redacted and not override_image_bytes:
            # Real-time redaction preview: draw solid black masks over non-rejected boxes
            for det in detections:
                if det.page_index != page.page_index or det.status == ReviewStatus.REJECTED:
                    continue
                x0, y0, x1, y1 = det.bbox.to_pixels(pixmap.width(), pixmap.height())
                mask_rect = QGraphicsRectItem(QRectF(x0, y0, max(2, x1 - x0), max(2, y1 - y0)))
                mask_rect.setPen(Qt.NoPen)
                mask_rect.setBrush(QBrush(QColor("#000000")))
                mask_rect.setZValue(5)
                self._scene.addItem(mask_rect)

        if self._show_overlays:
            for det in detections:
                if det.page_index != page.page_index:
                    continue
                x0, y0, x1, y1 = det.bbox.to_pixels(pixmap.width(), pixmap.height())
                rect = QRectF(x0, y0, max(2, x1 - x0), max(2, y1 - y0))
                item = _OverlayBoxItem(
                    rect,
                    det,
                    is_selected=(det.detection_id == selected_id),
                    on_click=self._handle_overlay_click,
                )
                item.setZValue(10)
                self._scene.addItem(item)
                self._overlay_items[det.detection_id] = item

        if fit_view:
            self.fit_to_window()

    def _handle_overlay_click(self, detection_id: str) -> None:
        self._selected_id = detection_id
        self.detection_selected.emit(detection_id)

    def zoom_in(self) -> None:
        self.scale(1.2, 1.2)

    def zoom_out(self) -> None:
        self.scale(1 / 1.2, 1 / 1.2)

    def fit_to_window(self) -> None:
        if not self._scene.sceneRect().isEmpty():
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.ControlModifier or True:
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        if self._draw_mode and event.button() == Qt.LeftButton and self._current_page is not None:
            pos = self.mapToScene(event.pos())
            self._drag_start = pos
            self._temp_rect_item = QGraphicsRectItem(QRectF(pos, pos))
            self._temp_rect_item.setPen(QPen(QColor("#16A34A"), 2.0, Qt.DashLine))
            self._temp_rect_item.setBrush(QBrush(QColor(22, 163, 74, 50)))
            self._temp_rect_item.setZValue(20)
            self._scene.addItem(self._temp_rect_item)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._draw_mode and self._drag_start is not None and self._temp_rect_item is not None:
            pos = self.mapToScene(event.pos())
            self._temp_rect_item.setRect(QRectF(self._drag_start, pos).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self._draw_mode
            and event.button() == Qt.LeftButton
            and self._drag_start is not None
            and self._temp_rect_item is not None
            and self._current_page is not None
        ):
            rect = self._temp_rect_item.rect().normalized()
            self._scene.removeItem(self._temp_rect_item)
            self._temp_rect_item = None
            self._drag_start = None

            if rect.width() >= 8 and rect.height() >= 8:
                bbox = NormalizedBBox.from_pixels(
                    rect.left(),
                    rect.top(),
                    rect.right(),
                    rect.bottom(),
                    self._current_page.width_px,
                    self._current_page.height_px,
                )
                manual_det = DetectionItem(
                    page_index=self._current_page.page_index,
                    category=PIICategory.MANUAL_CUSTOM,
                    bbox=bbox,
                    confidence=1.0,
                    method=DetectionMethod.MANUAL,
                    raw_text="",
                    preview_text="[MANUAL REGION]",
                    rationale="Manually drawn by reviewer",
                    status=ReviewStatus.APPROVED,
                )
                self.manual_box_created.emit(manual_det)
            event.accept()
            return
        super().mouseReleaseEvent(event)
