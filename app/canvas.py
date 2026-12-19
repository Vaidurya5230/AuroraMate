"""照片画布控件（app 层）。

显示照片，并支持在照片上绘制蒙版（线性渐变/径向渐变/画笔）。
负责把窗口坐标换算成图片坐标——这是缩放显示下的关键。
"""

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel

from engine.image_io import to_bytes
from engine.mask import linear_gradient_mask, paint_on_mask, radial_gradient_mask


class PhotoCanvas(QLabel):
    # 蒙版发生变化时发出，供主窗口重绘/记历史
    maskChanged = Signal()
    maskDragStarted = Signal()
    maskDragFinished = Signal()

    TOOL_NONE = "none"
    TOOL_LINEAR = "linear"
    TOOL_RADIAL = "radial"
    TOOL_BRUSH = "brush"
    TOOL_ERASER = "eraser"

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #2b2b2b;")
        self.setMouseTracking(True)

        self._pixmap = None
        self._image_size = None  # 原图尺寸 (w, h)
        self._display_rect = None  # 缩放后图片在控件里的位置 (x, y, w, h)
        self._mask = None  # 蒙版数组 (h, w)，None 表示未创建
        self._show_mask = False  # 是否叠加显示蒙版

        self._tool = self.TOOL_NONE
        self._brush_size = 40
        self._brush_hardness = 0.6
        self._dragging = False
        self._drag_start = None  # 图片坐标
        self._last_point = None

    # ---------- 显示 ----------

    def set_image(self, image):
        """设置要显示的图像（只显示原图，蒙版另外叠加）。"""
        if image is None:
            self._pixmap = None
            self._image_size = None
            self.clear()
            return
        self._image_size = image.size
        w, h = image.size
        qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimage)
        self._rescale()

    def set_mask(self, mask):
        """从外部设置蒙版（撤销/跳转时用）。"""
        self._mask = None if mask is None else np.array(mask, dtype=np.float32)
        self._refresh_display()

    def mask(self):
        return self._mask

    def set_tool(self, tool):
        self._tool = tool
        self.setCursor(Qt.CrossCursor if tool != self.TOOL_NONE else Qt.ArrowCursor)

    def set_brush_size(self, size):
        self._brush_size = size

    def set_show_mask(self, show):
        self._show_mask = show
        self._refresh_display()

    def _rescale(self):
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        # 计算缩放后图片在控件中的位置（QLabel 居中显示）
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._display_rect = (x, y, scaled.width(), scaled.height())
        self.setPixmap(scaled)
        self._refresh_display()

    def _refresh_display(self):
        """把蒙版以半透明叠加到图片上显示。"""
        if self._pixmap is None:
            return
        base = self._pixmap.copy()
        if self._show_mask and self._mask is not None:
            from PySide6.QtGui import QBrush, QColor, QPainter
            painter = QPainter(base)
            dx, dy, dw, dh = self._display_rect
            sx = dw / self._image_size[0]
            sy = dh / self._image_size[1]
            # 按蒙版逐像素画半透明红色叠加（降采样以控制性能）
            step = max(1, int(self._image_size[0] / 300))
            h, w = self._mask.shape
            for py in range(0, h, step):
                for px in range(0, w, step):
                    v = float(self._mask[py, px])
                    if v < 0.05:
                        continue
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QBrush(QColor(255, 60, 60, int(v * 110))))
                    painter.drawRect(
                        int(dx + px * sx), int(dy + py * sy),
                        int(np.ceil(step * sx)), int(np.ceil(step * sy)),
                    )
            painter.end()
        self.setPixmap(base)

    # ---------- 坐标换算 ----------

    def _to_image_pos(self, widget_pos):
        """控件坐标 → 图片像素坐标；点在图片外返回 None。"""
        if self._display_rect is None or self._image_size is None:
            return None
        dx, dy, dw, dh = self._display_rect
        x, y = widget_pos.x(), widget_pos.y()
        if not (dx <= x < dx + dw and dy <= y < dy + dh):
            return None
        ix = int((x - dx) / dw * self._image_size[0])
        iy = int((y - dy) / dh * self._image_size[1])
        ix = max(0, min(self._image_size[0] - 1, ix))
        iy = max(0, min(self._image_size[1] - 1, iy))
        return (ix, iy)

    # ---------- 鼠标交互 ----------

    def mousePressEvent(self, event):
        if self._tool == self.TOOL_NONE or self._image_size is None:
            return
        pos = self._to_image_pos(event.position())
        if pos is None:
            return
        self._dragging = True
        self._drag_start = pos
        self._last_point = pos
        if self._mask is None:
            self._mask = np.zeros((self._image_size[1], self._image_size[0]), dtype=np.float32)
        self.maskDragStarted.emit()

        if self._tool in (self.TOOL_BRUSH, self.TOOL_ERASER):
            self._paint_at(pos, pos)

    def mouseMoveEvent(self, event):
        if not self._dragging:
            return
        pos = self._to_image_pos(event.position())
        if pos is None:
            return
        if self._tool in (self.TOOL_BRUSH, self.TOOL_ERASER):
            # 沿上次到本次的连线密集补点，避免快速拖动出现断点
            self._paint_line(self._last_point, pos)
            self._last_point = pos
        else:
            # 渐变类：预览用起点到当前点
            self._preview_gradient(pos)
        self.maskChanged.emit()

    def mouseReleaseEvent(self, event):
        if not self._dragging:
            return
        pos = self._to_image_pos(event.position())
        if pos is None:
            pos = self._last_point
        self._dragging = False
        self.maskDragFinished.emit()

    def _paint_at(self, pos, _unused):
        erase = self._tool == self.TOOL_ERASER
        paint_on_mask(
            self._mask, pos[0], pos[1], self._brush_size / 2,
            hardness=self._brush_hardness, erase=erase,
        )
        self._refresh_display()

    def _paint_line(self, p0, p1):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        steps = max(1, int(np.hypot(dx, dy) / max(1, self._brush_size / 4)))
        for i in range(1, steps + 1):
            x = int(p0[0] + dx * i / steps)
            y = int(p0[1] + dy * i / steps)
            self._paint_at((x, y), None)

    def _preview_gradient(self, current):
        w, h = self._image_size
        if self._tool == self.TOOL_LINEAR:
            self._mask = linear_gradient_mask((w, h), self._drag_start, current)
        elif self._tool == self.TOOL_RADIAL:
            radius = max(1, int(np.hypot(
                current[0] - self._drag_start[0], current[1] - self._drag_start[1]
            )))
            self._mask = radial_gradient_mask((w, h), self._drag_start, radius)
        self._refresh_display()
