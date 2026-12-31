"""照片画布控件（app 层）。

显示照片，并支持：
- 蒙版绘制（线性渐变/径向渐变/画笔）
- 裁剪框交互（拖动/缩放/比例锁定）
负责把窗口坐标换算成图片坐标——这是缩放显示下的关键。
"""

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRect, QSize, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QImage
from PySide6.QtWidgets import QLabel, QSizePolicy

from engine.image_io import to_bytes
from engine.mask import (
    linear_gradient_mask,
    paint_on_mask,
    polygon_mask,
    radial_gradient_mask,
)

from .navigator import NavigatorWidget


class PhotoCanvas(QLabel):
    maskChanged = Signal()
    maskDragStarted = Signal()
    maskDragFinished = Signal()
    cropChanged = Signal()
    # AI 选区：单击某点请求 SAM 分割。参数 (图片x, 图片y, 是否正点)
    aiClickRequested = Signal(int, int, bool)
    # 前后对比滑杆被拖动，参数 0~1
    splitMoved = Signal(float)
    # 显示缩放倍率变化（1.0 = 适应窗口）
    zoomChanged = Signal(float)

    TOOL_NONE = "none"
    TOOL_LINEAR = "linear"
    TOOL_RADIAL = "radial"
    TOOL_BRUSH = "brush"
    TOOL_LASSO = "lasso"
    TOOL_AI = "ai"
    TOOL_ZOOM = "zoom"   # 鼠标模式：拖动平移，单击不触发 AI 选区

    # 裁剪框手柄命中区域（图片像素）
    HANDLE = 18

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #2b2b2b;")
        self.setMouseTracking(True)
        # 让画布可被布局压缩：QLabel 设大图后 sizeHint 很大，
        # 不设置这个会把下方直方图挤出可视区域
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(1, 1)

        self._pixmap = None       # 原始尺寸图
        self._scaled_pixmap = None  # 缩放到控件后的图（叠加绘制的基准）
        self._image_size = None
        self._display_rect = None
        self._mask = None
        self._show_mask = False

        self._tool = self.TOOL_NONE
        self._brush_size = 40
        self._brush_hardness = 0.6
        self._dragging = False
        self._drag_start = None
        self._last_point = None
        self._lasso_points = []  # 套索拖动经过的图片坐标点

        # AI 工具：区分「单击选区」和「按住拖动=画笔微调」
        self._ai_press_pos = None   # 按下时的屏幕坐标 (x, y)
        self._ai_dragging = False   # 是否已进入拖动微调
        # 「从蒙版减」模式下拖动默认擦除；Shift 在两种模式下都表示反转方向
        self._ai_drag_erase = False

        # 裁剪框
        self._crop_mode = False
        self._crop_box = None       # (x, y, w, h) 图片像素
        self._crop_ratio = (0, 0)   # (宽, 高)，(0,0) 表示自由
        self._crop_drag = None      # 当前拖动类型：'move' 或 'nw/ne/sw/se'

        # 前后对比滑杆：左侧原图、右侧当前调整结果
        self._compare_pixmap = None
        self._compare_scaled = None
        self._split_enabled = False
        self._split_ratio = 0.5
        self._split_dragging = False

        # 显示缩放（只影响预览，不改动图片本身）
        self._zoom = 1.0
        self._max_zoom = 8.0
        self._offset = (0.0, 0.0)   # 整张显示图左上角在控件里的坐标
        self._pan_dragging = False
        self._pan_start = None

        # 导航器小窗（浮在右下角，跟随缩放/平移更新视野框）
        self._navigator = NavigatorWidget(self)
        self._navigator.navigateRequested.connect(self._on_navigator_navigate)
        self._navigator.raise_()

    # ---------- 导航器 ----------

    def navigator(self):
        return self._navigator

    def set_navigator_visible(self, visible):
        self._navigator.setVisible(bool(visible))
        if visible:
            self._navigator.raise_()
            self._update_navigator()

    def _reposition_navigator(self):
        # 导航器被主窗口放进左栏后就不再是画布子控件，由布局管理位置
        if self._navigator.parentWidget() is not self:
            return
        margin = 12
        x = max(0, self.width() - self._navigator.width() - margin)
        y = max(0, self.height() - self._navigator.height() - margin)
        self._navigator.move(x, y)

    def _update_navigator(self):
        if self._display_rect is None or self._pixmap is None:
            return
        dx, dy, dw, dh = self._display_rect
        if dw < 1 or dh < 1:
            return
        # 控件可见区域与显示图的交集，换成图片归一化坐标
        vx0, vy0 = max(0, -dx), max(0, -dy)
        vx1, vy1 = min(self.width() - dx, dw), min(self.height() - dy, dh)
        if vx1 <= vx0 or vy1 <= vy0:
            self._navigator.set_viewport((0, 0, 1, 1))
            return
        self._navigator.set_viewport((
            vx0 / dw, vy0 / dh, vx1 / dw, vy1 / dh
        ))

    def _on_navigator_navigate(self, nx, ny):
        """把导航器点中的位置移到画布中央（仅在放大时有效）。"""
        if self._display_rect is None or self._zoom <= 1.001:
            return
        _dx, _dy, dw, dh = self._display_rect
        self._offset = (
            self.width() / 2.0 - nx * dw,
            self.height() / 2.0 - ny * dh,
        )
        self._clamp_offset()
        self._refresh_display()

    # ---------- 显示 ----------

    def set_image(self, image, preserve_view: bool = False):
        """设置显示的图像。

        preserve_view=True 时保留当前缩放倍率与平移位置（用于调整参数后的
        原地重绘，避免放大观察细节时一改滑块就弹回适应窗口）；
        打开新图、裁剪/旋转/扩图等改变画布的操作保持默认 False 回到适应窗口。
        """
        if image is None:
            self._pixmap = None
            self._image_size = None
            self._display_rect = None
            self._navigator.set_image(None)
            self.clear()
            return
        self._image_size = image.size
        w, h = image.size
        qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimage)
        self._navigator.set_image(image)
        if not preserve_view:
            # 换图后回到适应窗口，避免上一张图的放大倍数/平移位置残留
            self._zoom = 1.0
            self._offset = (0.0, 0.0)
        self._rescale()
        self._refresh_display()
        self.zoomChanged.emit(self._zoom)

    def set_compare_image(self, image):
        """设置滑杆左侧显示的原图；传 None 清除。"""
        if image is None:
            self._compare_pixmap = None
            self._compare_scaled = None
        else:
            w, h = image.size
            qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
            self._compare_pixmap = QPixmap.fromImage(qimage)
            self._compare_scaled = None
            self._rescale_compare()
        self._refresh_display()

    def set_split_enabled(self, enabled):
        self._split_enabled = bool(enabled)
        self._refresh_display()

    def set_split_ratio(self, ratio):
        self._split_ratio = max(0.0, min(1.0, float(ratio)))
        self._refresh_display()

    def split_ratio(self):
        return self._split_ratio

    def _rescale_compare(self):
        if self._compare_pixmap is None or self._display_rect is None:
            return
        target = QSize(self._display_rect[2], self._display_rect[3])
        self._compare_scaled = self._compare_pixmap.scaled(
            target, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

    def _split_handle_x(self):
        if not self._split_enabled or self._display_rect is None:
            return None
        dx, dy, dw, dh = self._display_rect
        return dx + dw * self._split_ratio

    def set_mask(self, mask):
        self._mask = None if mask is None else np.array(mask, dtype=np.float32)
        self._refresh_display()

    def mask(self):
        return self._mask

    def set_tool(self, tool):
        self._tool = tool
        self._lasso_points = []
        if not self._crop_mode:
            if tool == self.TOOL_ZOOM:
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.CrossCursor if tool != self.TOOL_NONE else Qt.ArrowCursor)

    def tool(self):
        return self._tool

    def set_brush_size(self, size):
        self._brush_size = size

    def set_ai_drag_erase(self, erase):
        """设置 AI 工具拖动时的默认方向：False=补画，True=擦除（从蒙版减模式）。"""
        self._ai_drag_erase = bool(erase)

    def set_show_mask(self, show):
        self._show_mask = show
        self._refresh_display()

    # ---------- 缩放 / 平移 ----------

    def zoom(self):
        return self._zoom

    def _clamp_offset(self):
        """放大时限制平移范围；未超出控件时居中，避免图片被拖出视野。"""
        if self._display_rect is None:
            return
        _dx, _dy, dw, dh = self._display_rect
        x, y = self._offset
        if dw <= self.width():
            x = (self.width() - dw) / 2.0
        else:
            x = max(self.width() - dw, min(0.0, x))
        if dh <= self.height():
            y = (self.height() - dh) / 2.0
        else:
            y = max(self.height() - dh, min(0.0, y))
        self._offset = (x, y)
        self._display_rect = (int(round(x)), int(round(y)), dw, dh)

    def _image_ratio_at(self, widget_pos):
        """控件坐标对应图片的归一化位置 (0~1)，不在图片上返回 None。"""
        if self._display_rect is None or widget_pos is None:
            return None
        dx, dy, dw, dh = self._display_rect
        x, y = widget_pos.x(), widget_pos.y()
        if not (dx <= x < dx + dw and dy <= y < dy + dh):
            return None
        return ((x - dx) / max(1, dw), (y - dy) / max(1, dh))

    def zoom_at(self, factor, anchor=None):
        """以 anchor（控件坐标）为中心缩放；anchor 为 None 时以画面中心为准。"""
        if self._pixmap is None:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        ratio = self._image_ratio_at(anchor)
        new_zoom = max(1.0, min(self._max_zoom, self._zoom * float(factor)))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        self._zoom = new_zoom
        self._rescale()
        if ratio is not None:
            dx, dy, dw, dh = self._display_rect
            target_x = dx + ratio[0] * dw
            target_y = dy + ratio[1] * dh
            self._offset = (
                self._offset[0] + anchor.x() - target_x,
                self._offset[1] + anchor.y() - target_y,
            )
            self._clamp_offset()
        self._refresh_display()
        self.zoomChanged.emit(self._zoom)

    def zoom_in(self):
        self.zoom_at(1.25)

    def zoom_out(self):
        self.zoom_at(1.0 / 1.25)

    def reset_zoom(self):
        """回到适应窗口。"""
        if self._pixmap is None:
            return
        self._zoom = 1.0
        self._offset = (0.0, 0.0)
        self._rescale()
        self._refresh_display()
        self.zoomChanged.emit(self._zoom)

    def zoom_actual(self):
        """放大到 1:1（一个图像像素对应一个屏幕像素）；小图保持适应窗口。"""
        if self._pixmap is None:
            return
        avail = self.size() - QSize(self.PADDING * 2, self.PADDING * 2)
        if avail.width() < 1 or avail.height() < 1:
            return
        fit = self._pixmap.scaled(avail, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        target = self._pixmap.width() / max(1, fit.width())
        self._zoom = max(1.0, min(self._max_zoom, target))
        self._offset = (0.0, 0.0)
        self._rescale()
        self._refresh_display()
        self.zoomChanged.emit(self._zoom)

    # ---------- 裁剪框 ----------

    def start_crop(self, box, ratio):
        """进入裁剪模式。box=(x,y,w,h)，ratio=(rw,rh)。"""
        self._crop_mode = True
        self._crop_box = list(box)
        self._crop_ratio = ratio
        self._tool = self.TOOL_NONE
        self.setCursor(Qt.ArrowCursor)
        self._refresh_display()

    def stop_crop(self):
        self._crop_mode = False
        self._crop_box = None
        self._crop_drag = None
        self.setCursor(Qt.ArrowCursor)
        self._refresh_display()

    def crop_box(self):
        return tuple(int(v) for v in self._crop_box) if self._crop_box else None

    def set_crop_ratio(self, ratio):
        """切换比例：以框中心为基准重新适配。"""
        self._crop_ratio = ratio
        if ratio == (0, 0) or self._crop_box is None:
            self._refresh_display()
            return
        from engine.crop import fit_ratio_box
        cx = self._crop_box[0] + self._crop_box[2] / 2
        cy = self._crop_box[1] + self._crop_box[3] / 2
        # 用当前框面积开方作为目标尺寸基准
        base = int(np.sqrt(self._crop_box[2] * self._crop_box[3]))
        rw, rh = ratio
        w = int(base * rw / max(rw, rh))
        h = int(base * rh / max(rw, rh))
        x = int(cx - w / 2)
        y = int(cy - h / 2)
        self._crop_box = self._clamp_box(x, y, w, h)
        self._refresh_display()

    def rotate_crop_ratio(self):
        """把当前比例宽高互换（4:3 ↔ 3:4）。"""
        rw, rh = self._crop_ratio
        if rw == 0 or rh == 0:
            return
        self.set_crop_ratio((rh, rw))

    def _clamp_box(self, x, y, w, h):
        """把裁剪框限制在图片范围内。"""
        iw, ih = self._image_size
        w = max(20, min(w, iw))
        h = max(20, min(h, ih))
        x = max(0, min(x, iw - w))
        y = max(0, min(y, ih - h))
        return [x, y, w, h]

    def _hit_handle(self, pos):
        """判断鼠标点在裁剪框的哪个手柄上。

        命中半径按屏幕像素换算：高分辨率图缩小时，
        固定图片像素会导致手柄在屏幕上只有几像素、根本点不中。
        """
        if self._crop_box is None or self._display_rect is None:
            return None
        x, y, w, h = self._crop_box
        ex, ey = x + w, y + h
        # 16 屏幕像素换算成图片像素的命中半径，四角更容易抓
        dx, dy, dw, dh = self._display_rect
        r = max(self.HANDLE, int(16 * self._image_size[0] / max(dw, 1)))
        corners = {
            "nw": (x, y), "ne": (ex, y), "sw": (x, ey), "se": (ex, ey),
        }
        for name, (hx, hy) in corners.items():
            if abs(pos[0] - hx) <= r and abs(pos[1] - hy) <= r:
                return name
        if x < pos[0] < ex and y < pos[1] < ey:
            return "move"
        return None

    def _drag_handle(self, handle, pos):
        """根据拖动的手柄和当前鼠标位置，更新裁剪框。"""
        x, y, w, h = self._crop_box
        iw, ih = self._image_size
        rw, rh = self._crop_ratio
        locked = rw > 0 and rh > 0

        if handle == "move":
            dx = pos[0] - self._last_point[0]
            dy = pos[1] - self._last_point[1]
            self._crop_box = self._clamp_box(x + dx, y + dy, w, h)
            self._last_point = pos
            self.cropChanged.emit()
            self._refresh_display()
            return

        # 四角缩放
        anchor = {
            "nw": (x + w, y + h), "ne": (x, y + h),
            "sw": (x + w, y), "se": (x, y),
        }[handle]
        ax, ay = anchor
        if locked:
            # 用鼠标到锚点的距离，按锁定比例算宽高
            raw_w = abs(pos[0] - ax)
            raw_h = abs(pos[1] - ay)
            if raw_w / rw > raw_h / rh:
                w = raw_w
                h = int(raw_w * rh / rw)
            else:
                h = raw_h
                w = int(raw_h * rw / rh)
            w, h = max(20, w), max(20, h)
            # 根据手柄方向决定框的新左上角
            nx = ax - w if handle in ("nw", "sw") else ax
            ny = ay - h if handle in ("nw", "ne") else ay
        else:
            nx = min(pos[0], ax)
            ny = min(pos[1], ay)
            w = abs(pos[0] - ax)
            h = abs(pos[1] - ay)
        self._crop_box = self._clamp_box(nx, ny, w, h)
        self.cropChanged.emit()
        self._refresh_display()

    # ---------- 显示刷新 ----------

    # 图片四周留白（屏幕像素）：避免裁剪框四角顶到控件边缘、难以拖动
    PADDING = 24

    def _rescale(self):
        if self._pixmap is None:
            return
        # 缩放目标尺寸扣掉四周留白，让图片周围有一圈深色空间
        avail = self.size()
        target = avail - QSize(self.PADDING * 2, self.PADDING * 2)
        if target.width() < 1 or target.height() < 1:
            return
        # 先算出适应窗口的尺寸，放大时再从原始 pixmap 重采样，
        # 而不是把已经缩小过的图拉大，这样放大后仍然清晰。
        fit = self._pixmap.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if self._zoom <= 1.001:
            scaled = fit
            self._offset = (0.0, 0.0)
        else:
            size = QSize(
                max(1, int(round(fit.width() * self._zoom))),
                max(1, int(round(fit.height() * self._zoom))),
            )
            scaled = self._pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._display_rect = (
            int(round(self._offset[0])), int(round(self._offset[1])),
            scaled.width(), scaled.height(),
        )
        self._clamp_offset()
        self._scaled_pixmap = scaled  # 记住缩放后的图，叠加绘制必须基于它
        self._rescale_compare()
        # 不要在 _rescale 里调 _refresh_display，避免重复缩放；
        # 有叠加内容时由 set_image/set_mask 等显式触发
        self.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_navigator()
        self._rescale()
        self._refresh_display()

    def _refresh_display(self):
        """在缩放后的图上叠加蒙版/裁剪框。画布尺寸 = 控件尺寸，
        图片贴在 (dx,dy)，所有叠加坐标都是屏幕坐标，避免错位。"""
        if self._scaled_pixmap is None or self._display_rect is None:
            return
        dx, dy, dw, dh = self._display_rect
        # 画布大小的底图，深色背景（图片外的留白）
        base = QPixmap(self.size())
        base.fill(QColor("#2b2b2b"))
        painter = QPainter(base)
        painter.drawPixmap(dx, dy, self._scaled_pixmap)

        # 前后对比：分割线左侧改画原图，右侧保持当前调整结果
        if self._split_enabled and self._compare_scaled is not None:
            split_x = dx + dw * self._split_ratio
            painter.save()
            painter.setClipRect(QRect(dx, dy, max(0, int(split_x - dx)), dh))
            painter.drawPixmap(dx, dy, self._compare_scaled)
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 230), 2))
            painter.drawLine(int(split_x), dy, int(split_x), dy + dh)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 230)))
            mid_y = dy + dh // 2
            painter.drawEllipse(QRect(int(split_x) - 7, mid_y - 7, 14, 14))

        # 蒙版叠加：按蒙版自身尺寸换算到屏幕（低清预览时尺寸与显示图不同）
        if self._show_mask and self._mask is not None:
            mh, mw = self._mask.shape
            msx, msy = dw / mw, dh / mh
            step = max(1, int(mw / 300))
            for py in range(0, mh, step):
                for px in range(0, mw, step):
                    v = float(self._mask[py, px])
                    if v < 0.05:
                        continue
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QBrush(QColor(255, 60, 60, int(v * 110))))
                    painter.drawRect(
                        int(dx + px * msx), int(dy + py * msy),
                        int(np.ceil(step * msx)) + 1, int(np.ceil(step * msy)) + 1,
                    )

        # 套索拖动中的轮廓预览（虚线闭合路径）
        if self._lasso_points and len(self._lasso_points) >= 2 and self._image_size:
            iw, ih = self._image_size
            sx, sy = dw / max(1, iw), dh / max(1, ih)
            points = [QPointF(dx + px * sx, dy + py * sy) for px, py in self._lasso_points]
            painter.setPen(QPen(QColor(255, 255, 255, 230), 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            for i in range(len(points) - 1):
                painter.drawLine(points[i], points[i + 1])
            painter.drawLine(points[-1], points[0])

        # 裁剪框：外部压暗 + 框线 + 三分线（坐标相对显示图）
        if self._crop_mode and self._crop_box is not None:
            cx, cy, cw, ch = self._crop_box
            sx, sy = dw / self._image_size[0], dh / self._image_size[1]
            rx, ry = int(dx + cx * sx), int(dy + cy * sy)
            rw, rh = int(cw * sx), int(ch * sy)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 0, 0, 130)))
            painter.drawRect(dx, dy, max(0, rx - dx), dh)                    # 左
            painter.drawRect(rx + rw, dy, max(0, dx + dw - rx - rw), dh)     # 右
            painter.drawRect(rx, dy, rw, max(0, ry - dy))                    # 上
            painter.drawRect(rx, ry + rh, rw, max(0, dy + dh - ry - rh))     # 下
            painter.setPen(QPen(QColor(255, 255, 255, 230), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(rx, ry, rw, rh)
            painter.setPen(QPen(QColor(255, 255, 255, 90), 1))
            for i in (1, 2):
                painter.drawLine(rx + rw * i // 3, ry, rx + rw * i // 3, ry + rh)
                painter.drawLine(rx, ry + rh * i // 3, rx + rw, ry + rh * i // 3)
            painter.setPen(QPen(QColor(255, 200, 80), 3))
            for hx, hy in [(rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)]:
                painter.drawLine(hx - 6, hy, hx + 6, hy)
                painter.drawLine(hx, hy - 6, hx, hy + 6)

        painter.end()
        self.setPixmap(base)
        self._update_navigator()

    # ---------- 坐标换算 ----------

    def _to_image_pos(self, widget_pos):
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
        if self._image_size is None:
            return
        if event.button() != Qt.LeftButton:
            return

        # 自由缩放模式：拖动只平移画面，绝不进入 AI 选区/画笔/裁剪
        if self._tool == self.TOOL_ZOOM:
            if self._zoom <= 1.001:
                return
            self._pan_dragging = True
            self._pan_start = (event.position().x(), event.position().y())
            self.setCursor(Qt.ClosedHandCursor)
            return

        pos = self._to_image_pos(event.position())
        if pos is None:
            return

        # 对比滑杆的手柄优先于蒙版/裁剪工具
        if self._split_enabled:
            handle_x = self._split_handle_x()
            if handle_x is not None and abs(event.position().x() - handle_x) <= 12:
                self._split_dragging = True
                return

        if self._crop_mode:
            handle = self._hit_handle(pos)
            if handle is None:
                return
            self._crop_drag = handle
            self._last_point = pos
            self._dragging = True
            return

        if self._tool == self.TOOL_NONE:
            return
        if self._tool == self.TOOL_AI:
            # 单击=AI 选点；按住拖动=在 AI 蒙版上画笔微调。
            # 先记下按下位置，松开时按是否移动过决定走哪条路。
            self._ai_press_pos = (event.position().x(), event.position().y())
            self._ai_dragging = False
            self._last_point = pos
            return
        self._dragging = True
        self._drag_start = pos
        self._last_point = pos
        if self._mask is None:
            self._mask = np.zeros((self._image_size[1], self._image_size[0]), dtype=np.float32)
        self.maskDragStarted.emit()
        if self._tool == self.TOOL_BRUSH:
            self._paint_at(pos, pos)
        elif self._tool == self.TOOL_LASSO:
            self._lasso_points = [pos]

    def mouseMoveEvent(self, event):
        if self._image_size is None:
            return

        if self._tool == self.TOOL_ZOOM and self._pan_dragging:
            dx = event.position().x() - self._pan_start[0]
            dy = event.position().y() - self._pan_start[1]
            self._offset = (self._offset[0] + dx, self._offset[1] + dy)
            self._pan_start = (event.position().x(), event.position().y())
            self._clamp_offset()
            self._refresh_display()
            return

        if self._split_dragging:
            dx, dy, dw, dh = self._display_rect
            self._split_ratio = max(0.0, min(1.0, (event.position().x() - dx) / max(1, dw)))
            self.splitMoved.emit(self._split_ratio)
            self._refresh_display()
            return
        if self._split_enabled:
            handle_x = self._split_handle_x()
            if handle_x is not None and abs(event.position().x() - handle_x) <= 12:
                self.setCursor(Qt.SizeHorCursor)
            elif not self._crop_mode and self._tool == self.TOOL_NONE:
                self.setCursor(Qt.ArrowCursor)

        pos = self._to_image_pos(event.position())
        if pos is None:
            return

        if self._crop_mode:
            if self._dragging and self._crop_drag:
                self._drag_handle(self._crop_drag, pos)
            else:
                handle = self._hit_handle(pos)
                cursor = {
                    "move": Qt.SizeAllCursor, "nw": Qt.SizeFDiagCursor,
                    "se": Qt.SizeFDiagCursor, "ne": Qt.SizeBDiagCursor,
                    "sw": Qt.SizeBDiagCursor,
                }.get(handle, Qt.ArrowCursor)
                self.setCursor(cursor)
            return

        if self._tool == self.TOOL_AI:
            # AI 工具下的拖动：直接在当前蒙版上涂抹微调
            if self._ai_press_pos is None:
                return
            move = np.hypot(
                event.position().x() - self._ai_press_pos[0],
                event.position().y() - self._ai_press_pos[1],
            )
            if not self._ai_dragging and move < 6:  # 6 屏幕像素内视为单击
                return
            if not self._ai_dragging:
                self._ai_dragging = True
                self._dragging = True
                if self._mask is None:
                    self._mask = np.zeros(
                        (self._image_size[1], self._image_size[0]), dtype=np.float32
                    )
                self.maskDragStarted.emit()
            # Shift 反转方向；默认方向由「从蒙版减」模式决定：
            # 新选区/加到蒙版 → 默认补画，Shift+拖动擦除
            # 从蒙版减       → 默认擦除，Shift+拖动补画
            shift = bool(event.modifiers() & Qt.ShiftModifier)
            erase = self._ai_drag_erase != shift
            self._paint_line(self._last_point, pos, erase=erase)
            self._last_point = pos
            self.maskChanged.emit()
            return

        if not self._dragging:
            return
        if self._tool == self.TOOL_LASSO:
            # 套索：记录拖动轨迹，仅画轮廓预览，松开时一次性填充成蒙版
            if not self._lasso_points:
                self._lasso_points = [pos]
            else:
                last = self._lasso_points[-1]
                if abs(pos[0] - last[0]) + abs(pos[1] - last[1]) >= 2:
                    self._lasso_points.append(pos)
            self._refresh_display()
            return
        if self._tool == self.TOOL_BRUSH:
            self._paint_line(self._last_point, pos)
            self._last_point = pos
        else:
            self._preview_gradient(pos)
        self.maskChanged.emit()

    def mouseReleaseEvent(self, event):
        if self._tool == self.TOOL_ZOOM and self._pan_dragging:
            self._pan_dragging = False
            self._pan_start = None
            self.setCursor(Qt.OpenHandCursor)
            return
        if self._split_dragging:
            self._split_dragging = False
            return
        if self._crop_mode:
            self._crop_drag = None
            self._dragging = False
            return

        if self._tool == self.TOOL_AI:
            pressed = self._ai_press_pos is not None
            dragged = self._ai_dragging
            self._ai_press_pos = None
            self._ai_dragging = False
            if not pressed:
                return
            if dragged:
                self._dragging = False
                self.maskDragFinished.emit()
            else:
                # 没拖动 → 当作 AI 选点
                pos = self._to_image_pos(event.position())
                if pos is not None:
                    positive = not bool(event.modifiers() & Qt.ShiftModifier)
                    self.aiClickRequested.emit(pos[0], pos[1], positive)
            return

        if not self._dragging:
            return
        pos = self._to_image_pos(event.position())
        if pos is None:
            pos = self._last_point
        if self._tool == self.TOOL_LASSO:
            if pos is not None and (not self._lasso_points or self._lasso_points[-1] != pos):
                self._lasso_points.append(pos)
            if len(self._lasso_points) >= 3:
                if self._mask is None:
                    self._mask = np.zeros(
                        (self._image_size[1], self._image_size[0]), dtype=np.float32
                    )
                region = polygon_mask(self._image_size, self._lasso_points, feather=1.0)
                if self._mask.shape == region.shape:
                    self._mask = np.maximum(self._mask, region)
                else:
                    self._mask = region
            self._lasso_points = []
            self._refresh_display()
        self._dragging = False
        self.maskDragFinished.emit()

    def wheelEvent(self, event):
        """滚轮随时缩放（以鼠标位置为中心）；无需按 Ctrl。"""
        delta = event.angleDelta().y()
        if delta == 0 or self._pixmap is None:
            event.ignore()
            return
        self.zoom_at(1.15 if delta > 0 else 1.0 / 1.15, event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        """自由缩放模式下双击：适应窗口 ↔ 2×，快速来回切换。"""
        if self._tool == self.TOOL_ZOOM and event.button() == Qt.LeftButton:
            if self._zoom > 1.001:
                self.reset_zoom()
            else:
                self.zoom_at(2.0, event.position())
            return
        super().mouseDoubleClickEvent(event)

    def _paint_at(self, pos, _unused, erase=None):
        if erase is None:
            erase = False
        paint_on_mask(
            self._mask, pos[0], pos[1], self._brush_size / 2,
            hardness=self._brush_hardness, erase=erase,
        )
        self._refresh_display()

    def _paint_line(self, p0, p1, erase=None):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        steps = max(1, int(np.hypot(dx, dy) / max(1, self._brush_size / 4)))
        for i in range(1, steps + 1):
            x = int(p0[0] + dx * i / steps)
            y = int(p0[1] + dy * i / steps)
            self._paint_at((x, y), None, erase=erase)

    def _preview_gradient(self, current):
        w, h = self._image_size
        if self._tool == self.TOOL_LINEAR:
            # invert=True：拖动起点（鼠标经过的后方）为选中区，终点方向渐隐
            self._mask = linear_gradient_mask(
                (w, h), self._drag_start, current, invert=True
            )
        elif self._tool == self.TOOL_RADIAL:
            radius = max(1, int(np.hypot(
                current[0] - self._drag_start[0], current[1] - self._drag_start[1]
            )))
            self._mask = radial_gradient_mask((w, h), self._drag_start, radius)
        self._refresh_display()
