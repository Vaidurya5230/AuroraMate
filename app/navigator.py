"""导航器小窗：显示整张图的缩略图与当前视野框，点击/拖动可跳转视野。"""

from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

PADDING = 6


class NavigatorWidget(QWidget):
    """浮在画布右下角的缩略图；viewport 用归一化坐标 (x0,y0,x1,y1)。"""

    navigateRequested = Signal(float, float)  # 目标视野中心 (nx, ny)

    def __init__(self, parent=None, width=168, height=128):
        super().__init__(parent)
        self.setFixedSize(width, height)
        self.setToolTip("导航器：点击或拖动可快速移动到画面位置")
        self._pixmap = None
        self._thumb_rect = QRectF()
        self._viewport = (0.0, 0.0, 1.0, 1.0)
        self._dragging = False
        self.setStyleSheet(
            "NavigatorWidget { background: #1f2937; border: 1px solid #4b5563; }"
        )

    def set_image(self, image):
        if image is None:
            self._pixmap = None
            self._thumb_rect = QRectF()
        else:
            w, h = image.size
            qimg = image.convert("RGB").toqimage() if hasattr(image, "toqimage") else None
            if qimg is None:
                from PySide6.QtGui import QImage
                from engine.image_io import to_bytes
                qimg = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
            self._pixmap = QPixmap.fromImage(qimg)
            self._update_thumb_rect()
        self.update()

    def _update_thumb_rect(self):
        if self._pixmap is None:
            self._thumb_rect = QRectF()
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        avail_w, avail_h = self.width() - 2 * PADDING, self.height() - 2 * PADDING
        scale = min(avail_w / max(1, pw), avail_h / max(1, ph))
        tw, th = pw * scale, ph * scale
        x = PADDING + (avail_w - tw) / 2.0
        y = PADDING + (avail_h - th) / 2.0
        self._thumb_rect = QRectF(x, y, tw, th)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_thumb_rect()

    def set_viewport(self, rect):
        """设置当前视野在图上的归一化范围 (x0, y0, x1, y1)。"""
        x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in rect]
        self._viewport = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self.update()

    def viewport(self):
        return self._viewport

    def _emit_from_pos(self, pos):
        r = self._thumb_rect
        if r.width() < 1 or r.height() < 1:
            return
        nx = (pos.x() - r.left()) / r.width()
        ny = (pos.y() - r.top()) / r.height()
        self.navigateRequested.emit(
            max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._emit_from_pos(event.position())

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._emit_from_pos(event.position())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = False

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1f2937"))
        r = self._thumb_rect
        if self._pixmap is None or r.width() < 1 or r.height() < 1:
            painter.setPen(QPen(QColor("#9ca3af"), 1))
            painter.drawText(self.rect(), Qt.AlignCenter, "导航器")
            painter.end()
            return
        painter.drawPixmap(r.toRect(), self._pixmap)

        x0, y0, x1, y1 = self._viewport
        box = QRectF(r.left() + x0 * r.width(), r.top() + y0 * r.height(),
                     max(2.0, (x1 - x0) * r.width()),
                     max(2.0, (y1 - y0) * r.height()))
        # 视野外压暗，视野框用亮色描边
        overlay = QColor(0, 0, 0, 110)
        painter.fillRect(QRectF(r.left(), r.top(), r.width(), box.top() - r.top()), overlay)
        painter.fillRect(QRectF(r.left(), box.bottom(), r.width(),
                                r.bottom() - box.bottom()), overlay)
        painter.fillRect(QRectF(r.left(), box.top(), box.left() - r.left(),
                                box.height()), overlay)
        painter.fillRect(QRectF(box.right(), box.top(), r.right() - box.right(),
                                box.height()), overlay)
        painter.setPen(QPen(QColor("#f59e0b"), 1.8))
        painter.drawRect(box)
        painter.end()
