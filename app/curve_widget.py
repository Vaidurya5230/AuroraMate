"""可拖拽的曲线编辑控件（RGB / 单通道共用）。

交互：拖动控制点调整曲线；双击空白处加点；双击或右键点击控制点删除；
首尾端点固定在 (0,0) 和 (1,1)，保证映射单调递增、不会出现黑屏。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, QRectF, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen, QBrush, QColor
from PySide6.QtWidgets import QWidget

from engine.extra import IDENTITY_CURVE, normalize_curve_points

PAD = 14
HIT_RADIUS = 10


class CurveWidget(QWidget):
    curveChanged = Signal()
    curveDragStarted = Signal()
    curveDragFinished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setMinimumWidth(160)
        self._points = normalize_curve_points(IDENTITY_CURVE)
        self._histogram = None
        self._active = None

    def set_points(self, points):
        self._points = normalize_curve_points(points)
        self.update()

    def points(self):
        return [list(p) for p in self._points]

    def is_identity(self) -> bool:
        return len(self._points) == 2

    def set_histogram(self, values):
        """传入 256 长度的亮度直方图计数，用于画曲线背景。"""
        if values is None or len(values) == 0:
            self._histogram = None
        else:
            arr = list(values)[:256]
            peak = max(arr) if max(arr) > 0 else 1
            self._histogram = [float(v) / peak for v in arr]
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(PAD, PAD, max(1, self.width() - 2 * PAD),
                      max(1, self.height() - 2 * PAD))

    def _to_widget(self, x, y) -> QPointF:
        r = self._plot_rect()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def _to_norm(self, pos) -> tuple[float, float]:
        r = self._plot_rect()
        x = (pos.x() - r.left()) / max(1.0, r.width())
        y = (r.bottom() - pos.y()) / max(1.0, r.height())
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    def _nearest_point(self, pos):
        best, dist = None, HIT_RADIUS
        for i, (x, y) in enumerate(self._points):
            p = self._to_widget(x, y)
            d = ((p.x() - pos.x()) ** 2 + (p.y() - pos.y()) ** 2) ** 0.5
            if d <= dist:
                best, dist = i, d
        return best

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        r = self._plot_rect()

        painter.fillRect(self.rect(), QColor("#ffffff"))
        painter.setPen(QPen(QColor("#e5e7eb"), 1))
        for i in range(1, 4):
            x = r.left() + r.width() * i / 4.0
            y = r.top() + r.height() * i / 4.0
            painter.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            painter.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        painter.drawRect(r)

        if self._histogram:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(148, 163, 184, 70)))
            bw = r.width() / len(self._histogram)
            for i, v in enumerate(self._histogram):
                if v > 0:
                    h = v * r.height() * 0.65
                    painter.drawRect(QRectF(r.left() + i * bw, r.bottom() - h,
                                            max(bw - 0.3, 0.5), h))

        # 恒等对角线
        painter.setPen(QPen(QColor("#cbd5e1"), 1, Qt.DashLine))
        painter.drawLine(self._to_widget(0, 0), self._to_widget(1, 1))

        # 曲线折线
        path = QPainterPath()
        for i, (x, y) in enumerate(self._points):
            p = self._to_widget(x, y)
            if i == 0:
                path.moveTo(p)
            else:
                path.lineTo(p)
        painter.setPen(QPen(QColor("#2563eb"), 2.2))
        painter.drawPath(path)

        # 控制点
        for i, (x, y) in enumerate(self._points):
            p = self._to_widget(x, y)
            painter.setBrush(QBrush(QColor("#2563eb") if i == self._active else QColor("#ffffff")))
            painter.setPen(QPen(QColor("#2563eb"), 1.8))
            painter.drawEllipse(p, 4.2, 4.2)
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            idx = self._nearest_point(event.position())
            if idx is not None and 0 < idx < len(self._points) - 1:
                del self._points[idx]
                self._active = None
                self.curveDragStarted.emit()
                self.curveChanged.emit()
                self.curveDragFinished.emit()
                self.update()
            return
        if event.button() != Qt.LeftButton:
            return
        idx = self._nearest_point(event.position())
        if idx is not None and 0 < idx < len(self._points) - 1:
            self.curveDragStarted.emit()
            self._active = idx
        else:
            self._active = None
        self.update()

    def mouseMoveEvent(self, event):
        if self._active is None:
            return
        idx = self._active
        x, y = self._to_norm(event.position())
        low = self._points[idx - 1][0] + 0.01
        high = self._points[idx + 1][0] - 0.01
        self._points[idx] = [round(max(low, min(high, x)), 4), round(y, 4)]
        self.curveChanged.emit()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._active is not None:
            self._active = None
            self.curveDragFinished.emit()
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        idx = self._nearest_point(event.position())
        self.curveDragStarted.emit()
        if idx is not None and 0 < idx < len(self._points) - 1:
            del self._points[idx]
        else:
            x, y = self._to_norm(event.position())
            if 0.01 < x < 0.99:
                self._points.append([round(x, 4), round(y, 4)])
                self._points.sort(key=lambda p: p[0])
        self._active = None
        self.curveChanged.emit()
        self.curveDragFinished.emit()
        self.update()
