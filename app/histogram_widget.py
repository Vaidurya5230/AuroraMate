"""直方图显示控件（app 层）。

用 QPainter 画 RGB 三条曲线；上方可拖拽调整五段影调（黑色/阴影/中间调/高光/白色）。
横向等分为五个区：左→右依次是黑色、阴影、中间调、高光、白色。
在某个区按住上下拖动，发出 tonesChanged(black, shadows, midtones, highlights, white) 信号。
"""

import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from engine.histogram import compute_histogram, smooth_histogram


class HistogramWidget(QWidget):
    # 拖拽过程中的实时数值；一次拖拽开始/结束用于界定一条历史
    tonesChanged = Signal(int, int, int, int, int)
    dragStarted = Signal()
    dragFinished = Signal()

    ZONE_NAMES = ("黑色", "阴影", "中间调", "高光", "白色")
    ZONE_COUNT = len(ZONE_NAMES)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(150)
        self.setMouseTracking(True)
        self._hist = None  # 形状 (3, 256)
        self._tones = [0] * self.ZONE_COUNT  # 黑色、阴影、中间调、高光、白色
        self._hover_zone = None
        self._drag_zone = None
        self._drag_start_y = 0
        self._last_y = 0
        self._drag_start_tones = [0] * self.ZONE_COUNT

    def tones(self):
        return tuple(self._tones)

    def set_tones(self, blacks=0, shadows=0, midtones=0, highlights=0, whites=0):
        """外部（撤销/跳转）设置数值，不发信号。"""
        self._tones = [
            int(blacks), int(shadows), int(midtones), int(highlights), int(whites)
        ]
        self.update()

    def set_image(self, image):
        if image is None:
            self._hist = None
        else:
            self._hist = compute_histogram(image)
        self.update()

    @staticmethod
    def _smooth_hist(hist):
        """兼容旧调用：显示层高斯平滑（实现移到 engine.histogram）。"""
        return smooth_histogram(hist, sigma=3.0)

    def _zone_at(self, x):
        """根据横坐标判断属于哪个区（0~4），越界返回 None。"""
        w = self.width()
        if w <= 0 or not (0 <= x < w):
            return None
        return min(self.ZONE_COUNT - 1, int(x / w * self.ZONE_COUNT))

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
        painter.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QColor("#1e1e1e"))
        zone_w = w / self.ZONE_COUNT

        # 五个区的背景高亮（鼠标悬停或拖拽的那个区）
        active = self._drag_zone if self._drag_zone is not None else self._hover_zone
        if active is not None:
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
            # 显示前先做一次高斯平滑填平空洞，再在对数域轻微平滑并重采样到
            # 像素级分辨率，配合抗锯齿画出专业软件那样的连续曲线。
            smoothed = smooth_histogram(self._hist, sigma=3.0)
            scaled = smooth_histogram(np.log1p(smoothed), sigma=0.7)
            max_val = scaled.max() or 1.0
            samples = max(2, min(int(w), 1024))
            src_x = np.linspace(0, 255, samples)
            bin_x = np.arange(256)
            for ch, color in enumerate(colors):
                ys = np.interp(src_x, bin_x, scaled[ch])
                points = QPolygonF()
                for i in range(samples):
                    x = src_x[i] / 255.0 * w
                    y = h - (ys[i] / max_val) * (h - 6) - 3
                    points.append(QPointF(x, y))
                painter.setPen(QPen(color, 1.4))
                painter.setBrush(Qt.NoBrush)
                painter.drawPolyline(points)

        # 五段分隔线
        painter.setPen(QPen(QColor(255, 255, 255, 40), 1))
        for k in range(1, self.ZONE_COUNT):
            x = int(k * w / self.ZONE_COUNT)
            painter.drawLine(x, 0, x, h)

        # 每段顶部画区名（小字），中间画指示线，非零或当前区显示数值
        font = QFont(painter.font())
        font.setPixelSize(10)
        painter.setFont(font)
        for zone, value in enumerate(self._tones):
            cx = int((zone + 0.5) * zone_w)
            color = QColor(255, 200, 80) if value != 0 else QColor(200, 200, 200, 140)
            painter.setPen(QPen(color, 2))
            y = h / 2 - value / 100.0 * (h / 2 - 12)
            half = max(8, min(18, int(zone_w * 0.28)))
            painter.drawLine(cx - half, int(y), cx + half, int(y))
            name_color = QColor(255, 220, 140) if zone == active else QColor(200, 200, 200, 160)
            painter.setPen(name_color)
            painter.drawText(int(zone * zone_w), 2, int(zone_w), 13,
                             Qt.AlignCenter, self.ZONE_NAMES[zone])
            if value != 0 or zone == active:
                painter.setPen(QColor(235, 235, 235))
                text_y = max(14, min(h - 15, int(y) - 15))
                painter.drawText(int(zone * zone_w), text_y, int(zone_w), 13,
                                 Qt.AlignCenter, f"{value:+d}")
