"""直方图显示控件（app 层）。

用 QPainter 画 RGB 三条曲线；上方可拖拽调整暗部/中间调/亮部。
横向分三个区：左1/3=阴影、中1/3=中间调、右1/3=高光。
在某个区按住上下拖动，发出 tonesChanged(shadows, midtones, highlights) 信号。
"""

import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from engine.histogram import compute_histogram


class HistogramWidget(QWidget):
    # 拖拽过程中的实时数值；一次拖拽开始/结束用于界定一条历史
    tonesChanged = Signal(int, int, int)
    dragStarted = Signal()
    dragFinished = Signal()

    ZONE_NAMES = ("阴影", "中间调", "高光")

    def __init__(self):
        super().__init__()
        self.setFixedHeight(150)
        self.setMouseTracking(True)
        self._hist = None  # 形状 (3, 256)
        self._tones = [0, 0, 0]  # 阴影、中间调、高光
        self._hover_zone = None
        self._drag_zone = None
        self._drag_start_y = 0
        self._drag_start_tones = [0, 0, 0]

    def tones(self):
        return tuple(self._tones)

    def set_tones(self, shadows, midtones, highlights):
        """外部（撤销/跳转）设置数值，不发信号。"""
        self._tones = [shadows, midtones, highlights]
        self.update()

    def set_image(self, image):
        if image is None:
            self._hist = None
        else:
            self._hist = compute_histogram(image)
        self.update()

    @staticmethod
    def _smooth_hist(hist):
        """对 (3,256) 的直方图做高斯平滑，消除空洞 bin 造成的梳齿尖峰。

        只在显示层平滑，不改动真实统计数据（_hist 保持原样）。
        """
        sigma = 2.0
        radius = int(sigma * 3)
        xs = np.arange(-radius, radius + 1)
        kernel = np.exp(-(xs ** 2) / (2 * sigma * sigma))
        kernel /= kernel.sum()
        out = np.empty_like(hist, dtype=np.float64)
        for ch in range(hist.shape[0]):
            padded = np.pad(hist[ch].astype(np.float64), radius, mode="edge")
            out[ch] = np.convolve(padded, kernel, mode="valid")
        return out

    def _zone_at(self, x):
        """根据横坐标判断属于哪个区（0/1/2），越界返回 None。"""
        if not (0 <= x < self.width()):
            return None
        return min(2, int(x / self.width() * 3))

    def _value_from_drag(self, zone):
        """根据鼠标当前位置相对起点的垂直位移，算出该区的新值。"""
        dy = self._drag_start_y - self._last_y
        # 往上拖 dy>0 数值变大；约 2 像素对应 1 个单位
        delta = int(dy / 2)
        return max(-100, min(100, self._drag_start_tones[zone] + delta))

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        zone = self._zone_at(event.position().x())
        if zone is None:
            return
        self._drag_zone = zone
        self._drag_start_y = event.position().y()
        self._last_y = event.position().y()
        self._drag_start_tones = list(self._tones)
        self.dragStarted.emit()

    def mouseMoveEvent(self, event):
        y = event.position().y()
        if self._drag_zone is not None:
            self._last_y = y
            value = self._value_from_drag(self._drag_zone)
            if value != self._tones[self._drag_zone]:
                self._tones[self._drag_zone] = value
                self.update()
                self.tonesChanged.emit(*self._tones)
        else:
            zone = self._zone_at(event.position().x())
            if zone != self._hover_zone:
                self._hover_zone = zone
                self.update()

    def mouseLeaveEvent(self, event):
        if self._hover_zone is not None:
            self._hover_zone = None
            self.update()

    def mouseReleaseEvent(self, event):
        if self._drag_zone is not None:
            self._drag_zone = None
            self.dragFinished.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QColor("#1e1e1e"))

        # 三个区的背景高亮（鼠标悬停或拖拽的那个区）
        active = self._drag_zone if self._drag_zone is not None else self._hover_zone
        if active is not None:
            zone_w = w / 3
            painter.fillRect(int(active * zone_w), 0, int(zone_w), h, QColor(255, 255, 255, 16))

        if self._hist is None:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "直方图（可分区拖动调整明暗）")
        else:
            colors = [
                QColor(255, 80, 80, 170),
                QColor(80, 255, 80, 170),
                QColor(80, 140, 255, 170),
            ]
            # 平滑：分区映射(adjust_tones)会压缩动态范围，导致某些亮度值被
            # 跳过、直方图出现规律的空洞 bin，对数缩放后放大成梳齿状尖峰。
            # 显示前做一次高斯平滑，抹掉空洞，得到专业软件那样的连续曲线。
            smoothed = self._smooth_hist(self._hist)
            scaled = np.log1p(smoothed)
            max_val = scaled.max() or 1.0
            for ch, color in enumerate(colors):
                points = QPolygonF()
                for i in range(256):
                    x = i / 255.0 * w
                    y = h - (scaled[ch, i] / max_val) * (h - 6) - 3
                    points.append(QPointF(x, y))
                painter.setPen(QPen(color, 1.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawPolyline(points)

        # 分区分隔线
        painter.setPen(QPen(QColor(255, 255, 255, 40), 1))
        for k in (1, 2):
            x = int(k * w / 3)
            painter.drawLine(x, 0, x, h)

        # 每个区画一条水平指示线，高度反映该区数值（-100在底，+100在顶）
        for zone, value in enumerate(self._tones):
            zone_w = w / 3
            cx = int((zone + 0.5) * zone_w)
            y = h / 2 - value / 100.0 * (h / 2 - 12)
            color = QColor(255, 200, 80) if value != 0 else QColor(200, 200, 200, 120)
            painter.setPen(QPen(color, 2))
            painter.drawLine(cx - 14, int(y), cx + 14, int(y))
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(cx - 40, 2, 80, 14, Qt.AlignCenter, f"{self.ZONE_NAMES[zone]} {value:+d}")
