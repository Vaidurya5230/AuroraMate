"""照片画布控件（app 层）。

显示照片，并支持：
- 蒙版绘制（线性渐变/径向渐变/画笔/套索）与 AI 选区点选
- 裁剪框交互（拖动/缩放/比例锁定）、Upright 引导线、镜头模糊焦点标记
- 仿制图章（Alt+点击取源、左键拖动涂抹、画笔圆环与取样点标记）
- 放大检视：按视口绘制、高 DPI 物理像素渲染、原图局部细节层
负责把窗口坐标换算成图片坐标——这是缩放显示下的关键。
"""

import math

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRect, QRectF, QSize, Signal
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
    # Upright 引导线画完：参数是当前显示图的图片像素坐标 (x0, y0, x1, y1)
    guideDrawn = Signal(float, float, float, float)
    # 镜头模糊：点击画面选焦点，参数为当前显示图的图片像素坐标 (x, y)
    focusPicked = Signal(float, float)
    # 视图变化（缩放/平移/尺寸变化/换图），主窗口据此按需渲染高分辨率细节
    viewChanged = Signal()
    # 仿制图章：Alt+点击设置取样点；拖动涂抹一笔（参数均为显示图归一化坐标 0~1）
    cloneSourcePicked = Signal(float, float)
    cloneStrokeStarted = Signal(float, float)
    cloneStrokeMoved = Signal(float, float)
    cloneStrokeFinished = Signal()
    cloneNeedsSource = Signal()

    TOOL_NONE = "none"
    TOOL_LINEAR = "linear"
    TOOL_RADIAL = "radial"
    TOOL_BRUSH = "brush"
    TOOL_LASSO = "lasso"
    TOOL_AI = "ai"
    TOOL_ZOOM = "zoom"   # 鼠标模式：拖动平移，单击不触发 AI 选区
    TOOL_GUIDE = "guide"  # Upright 引导模式：拖动画面画一条参考直线
    TOOL_FOCUS = "focus"  # 镜头模糊：单击画面选择焦点的位置
    TOOL_CLONE = "clone"  # 仿制图章：Alt+点击取源，左键拖动涂抹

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
        self._scaled_pixmap = None  # 兼容旧属性：不再预生成整张缩放图
        self._fit_cache = None    # 适应窗口时按设备像素预缩小的显示图
        self._fit_cache_key = None
        self._compare_fit_cache = None
        self._compare_fit_cache_key = None
        # 高分辨率细节层（放大检视时由主窗口按视口渲染的原图细节，叠在底图上）
        self._detail_pixmap = None
        self._detail_src_rect = None  # 对应底图的图片像素区域 (x0,y0,x1,y1)
        # 整张原图的全分辨率尺寸（用于 1:1 按钮；未设置时按当前显示图算）
        self._source_full_size = None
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

        # Upright 引导线（图片像素坐标，由主窗口换算后传入；只负责显示）
        self._guides = []          # [(x0, y0, x1, y1), ...]
        self._guide_start = None   # 当前正在拖的引导线起点
        self._guide_current = None

        # 镜头模糊的焦点标记（图片像素坐标；只负责显示）
        self._focus_point = None

        # 仿制图章（均使用显示图归一化坐标 0~1，缩放/预览分辨率变化也不失效）
        self._clone_source = None       # 取样点标记位置
        self._clone_cursor = None       # 画笔圆环位置（鼠标悬停/拖动时）
        self._clone_radius_norm = 0.01  # 笔刷半径 / 显示图宽
        self._clone_dragging = False
        self._clone_live_offset = None  # 拖动中取样偏移（用于让取样标记跟随）
        # 鼠标中键拖动平移（所有工具通用；仿制图章时不用切回鼠标模式也能挪画面）
        self._mid_panning = False
        self._mid_pan_start = None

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
        # 最大放大倍数用「相对原图像素的百分比」表示：20000% 即一个原图像素占 200 个屏幕像素
        self._max_zoom_percent = 20000.0
        self._max_zoom = None  # 兼容旧属性，实际上限由 zoom_limit() 按画布尺寸换算
        self._offset = (0.0, 0.0)   # 整张显示图左上角在控件里的坐标
        self._pan_dragging = False
        self._pan_start = None

        # 导航器小窗（跟随缩放/平移更新视野框）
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
        self._detail_pixmap = None
        self._detail_src_rect = None
        if image is None:
            self._pixmap = None
            self._image_size = None
            self._display_rect = None
            self._fit_cache = None
            self._fit_cache_key = None
            self._navigator.set_image(None)
            self.clear()
            return
        self._image_size = image.size
        w, h = image.size
        qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimage)
        self._fit_cache = None
        self._fit_cache_key = None
        self._navigator.set_image(image)
        if not preserve_view:
            # 换图后回到适应窗口，避免上一张图的放大倍数/平移位置残留
            self._zoom = 1.0
            self._offset = (0.0, 0.0)
        self._rescale()
        self._refresh_display()
        self.zoomChanged.emit(self._zoom)

    def set_source_full_size(self, size):
        """告诉画布整张原图的分辨率 (宽, 高)，1:1 按钮按原图像素取景。"""
        self._source_full_size = None if size is None else (int(size[0]), int(size[1]))

    def set_detail_image(self, image, src_rect):
        """设置放大检视的高分辨率细节层。

        image: PIL 图（原图对应区域的全分辨率渲染结果）；
        src_rect: 该区域在当前显示底图上的图片像素坐标 (x0, y0, x1, y1)。
        细节层只影响显示，不改变图片尺寸、坐标映射和任何交互。
        """
        if image is None or src_rect is None:
            self.clear_detail_image()
            return
        w, h = image.size
        qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
        self._detail_pixmap = QPixmap.fromImage(qimage)
        self._detail_src_rect = tuple(float(v) for v in src_rect)
        self.update()

    def clear_detail_image(self):
        if self._detail_pixmap is not None or self._detail_src_rect is not None:
            self._detail_pixmap = None
            self._detail_src_rect = None
            self.update()

    def visible_image_rect(self, margin=0.0):
        """当前视口可见的底图区域（图片像素坐标，浮点，已裁剪到图内）。

        未放大（适应窗口）时返回 None；margin 为向四周额外扩展的比例。
        """
        if self._display_rect is None or self._image_size is None or self._zoom <= 1.001:
            return None
        dx, dy, dw, dh = self._display_rect
        vx0 = max(0, dx)
        vy0 = max(0, dy)
        vx1 = min(self.width(), dx + dw)
        vy1 = min(self.height(), dy + dh)
        if vx1 <= vx0 or vy1 <= vy0:
            return None
        iw, ih = self._image_size
        x0 = (vx0 - dx) / max(1, dw) * iw
        x1 = (vx1 - dx) / max(1, dw) * iw
        y0 = (vy0 - dy) / max(1, dh) * ih
        y1 = (vy1 - dy) / max(1, dh) * ih
        mx = (x1 - x0) * max(0.0, float(margin))
        my = (y1 - y0) * max(0.0, float(margin))
        return (
            max(0.0, x0 - mx), max(0.0, y0 - my),
            min(float(iw), x1 + mx), min(float(ih), y1 + my),
        )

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
        self._compare_fit_cache = None
        self._compare_fit_cache_key = None
        self._refresh_display()

    def set_split_enabled(self, enabled):
        self._split_enabled = bool(enabled)
        if not self._split_enabled:
            self._split_dragging = False
        self._refresh_display()

    def set_split_ratio(self, ratio):
        self._split_ratio = max(0.0, min(1.0, float(ratio)))
        self._refresh_display()

    def split_ratio(self):
        return self._split_ratio

    def _split_handle_x(self):
        if not self._split_enabled or self._display_rect is None:
            return None
        dx, dy, dw, dh = self._display_rect
        return dx + dw * self._split_ratio

    def _split_handle_hit(self, x, y=None):
        """坐标 (x, y) 是否落在对比滑杆的手柄上（横向 ±14px，纵向在画面范围内）。"""
        if not self._split_enabled or self._display_rect is None:
            return False
        handle_x = self._split_handle_x()
        if handle_x is None or abs(x - handle_x) > 14:
            return False
        if y is None:
            return True
        dy, dh = self._display_rect[1], self._display_rect[3]
        return dy - 12 <= y <= dy + dh + 12

    def set_mask(self, mask):
        self._mask = None if mask is None else np.array(mask, dtype=np.float32)
        self._refresh_display()

    def mask(self):
        return self._mask

    def set_guides(self, lines):
        """设置要叠加显示的引导线（当前显示图的图片像素坐标）。"""
        self._guides = [tuple(float(v) for v in line) for line in (lines or [])]
        self._refresh_display()

    def guides(self):
        return list(self._guides)

    def set_focus_point(self, x=None, y=None):
        """设置/清除焦点标记（图片像素坐标）；传 None 清除。"""
        if x is None or y is None:
            self._focus_point = None
        else:
            self._focus_point = (float(x), float(y))
        if self._pixmap is not None:
            self._refresh_display()

    def focus_point(self):
        return self._focus_point

    def set_clone_source(self, u=None, v=None):
        """设置/清除仿制取样点（显示图归一化坐标）；传 None 清除。"""
        if u is None or v is None:
            self._clone_source = None
        else:
            self._clone_source = (float(u), float(v))
        if self._tool == self.TOOL_CLONE:
            self.update()

    def clone_source(self):
        return self._clone_source

    def set_clone_radius(self, radius_norm):
        """设置仿制画笔圆环半径（相对显示图宽度的比例）。"""
        try:
            value = float(radius_norm)
        except (TypeError, ValueError):
            value = 0.01
        self._clone_radius_norm = max(0.0, value)
        if self._tool == self.TOOL_CLONE:
            self.update()

    def set_clone_live_offset(self, du=None, dv=None):
        """拖动中告知取样标记相对画笔的偏移（归一化）；None 表示停止跟随。"""
        if du is None or dv is None:
            self._clone_live_offset = None
        else:
            self._clone_live_offset = (float(du), float(dv))
        if self._tool == self.TOOL_CLONE:
            self.update()

    def set_clone_preview_image(self, image):
        """仿制拖动中的实时预览：替换当前显示图，不改尺寸/缩放/交互状态。"""
        if image is None or self._image_size is None:
            return
        w, h = image.size
        qimage = QImage(to_bytes(image), w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimage)
        self._fit_cache = None
        self._fit_cache_key = None
        self.update()

    def set_tool(self, tool):
        self._tool = tool
        self._lasso_points = []
        if tool != self.TOOL_GUIDE:
            self._guide_start = None
            self._guide_current = None
        if tool != self.TOOL_CLONE:
            # 离开仿制图章时撤掉画笔圆环与拖动状态，保留取样点供下次回来使用
            self._clone_cursor = None
            self._clone_dragging = False
            self._clone_live_offset = None
        if self._guides:
            self._refresh_display()
        else:
            self.update()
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

    def zoom_limit(self):
        """当前画布允许的最大缩放倍数（按显示百分比上限换算，随窗口尺寸/原图大小变化）。"""
        fit = self._fit_size()
        if fit is None or fit.width() <= 0 or self._pixmap is None:
            return None
        src_w = (self._source_full_size[0] if self._source_full_size
                 else self._pixmap.width())
        if src_w <= 0:
            return None
        dpr = float(self.devicePixelRatioF() or 1.0)
        max_display_w = src_w * (float(self._max_zoom_percent) / 100.0) / max(dpr, 1e-6)
        return max(1.0, max_display_w / fit.width())

    def zoom_at(self, factor, anchor=None):
        """以 anchor（控件坐标）为中心缩放；anchor 为 None 时以画面中心为准。"""
        if self._pixmap is None:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        ratio = self._image_ratio_at(anchor)
        new_zoom = max(1.0, self._zoom * float(factor))
        if not math.isfinite(new_zoom):
            return
        limit = self.zoom_limit()
        if limit is not None:
            new_zoom = min(new_zoom, limit)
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
        """放大到 1:1（一个原图像素对应一个屏幕物理像素）；小图保持适应窗口。"""
        if self._pixmap is None:
            return
        fit = self._fit_size()
        if fit is None:
            return
        dpr = float(self.devicePixelRatioF() or 1.0)
        # 有全分辨率原图时，1:1 = 一个原图像素对应一个屏幕物理像素（类似 LR 的 100%）
        src_w = (self._source_full_size[0] if self._source_full_size
                 else self._pixmap.width())
        target = (src_w / max(dpr, 1e-6)) / max(1, fit.width())
        limit = self.zoom_limit()
        if limit is not None:
            target = min(target, limit)
        self._zoom = max(1.0, target)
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

    def _fit_size(self):
        """适应窗口时图片的显示尺寸（逻辑像素，已扣除四周留白）。"""
        if self._pixmap is None:
            return None
        target = self.size() - QSize(self.PADDING * 2, self.PADDING * 2)
        if target.width() < 1 or target.height() < 1:
            return None
        iw, ih = max(1, self._pixmap.width()), max(1, self._pixmap.height())
        scale = min(target.width() / iw, target.height() / ih)
        return QSize(max(1, int(round(iw * scale))), max(1, int(round(ih * scale))))

    def _rescale(self):
        """只更新图片的显示矩形（逻辑坐标），不再预先缩放出整张放大图。

        放大时直接把源图按视口可见区域画到屏幕，避免 8 倍缩放时生成
        8000×5000 的超大 QPixmap（既慢又占内存），同时保留真实的细节。
        """
        if self._pixmap is None:
            return
        fit = self._fit_size()
        if fit is None:
            return
        limit = self.zoom_limit()
        if limit is not None and self._zoom > limit:
            self._zoom = limit
        if self._zoom <= 1.001:
            dw, dh = fit.width(), fit.height()
            self._offset = (0.0, 0.0)
        else:
            dw = max(1, int(round(fit.width() * self._zoom)))
            dh = max(1, int(round(fit.height() * self._zoom)))
        self._display_rect = (
            int(round(self._offset[0])), int(round(self._offset[1])), dw, dh,
        )
        self._clamp_offset()
        self._scaled_pixmap = None
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_navigator()
        self._rescale()
        self._refresh_display()

    def _refresh_display(self):
        """请求重绘画布（背景、图片、蒙版/裁剪框等叠加层都在 paintEvent 里按视口画）。"""
        self._update_navigator()
        self.update()
        self.viewChanged.emit()

    def _fit_pixmap(self, pixmap, cache_attr, key_attr):
        """适应窗口时按设备像素预缩小图片（高质量重采样，高 DPI 也清晰）。"""
        dpr = float(self.devicePixelRatioF() or 1.0)
        dx, dy, dw, dh = self._display_rect
        key = (dw, dh, round(dpr, 3), id(pixmap))
        cache = getattr(self, cache_attr, None)
        if cache is not None and getattr(self, key_attr, None) == key:
            return cache
        tw = max(1, int(round(dw * dpr)))
        th = max(1, int(round(dh * dpr)))
        cache = pixmap.scaled(tw, th, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        cache.setDevicePixelRatio(dpr)
        setattr(self, cache_attr, cache)
        setattr(self, key_attr, key)
        return cache

    def _paint_photo(self, painter, pixmap, cache_attr, key_attr):
        """把图片画到当前视口：只绘制可见区域，按物理像素重采样。"""
        if pixmap is None or self._display_rect is None:
            return
        dx, dy, dw, dh = self._display_rect
        vx0 = max(0, dx)
        vy0 = max(0, dy)
        vx1 = min(self.width(), dx + dw)
        vy1 = min(self.height(), dy + dh)
        if vx1 <= vx0 or vy1 <= vy0:
            return
        if self._zoom <= 1.001:
            cache = self._fit_pixmap(pixmap, cache_attr, key_attr)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawPixmap(QPointF(dx, dy), cache)
            return
        iw, ih = pixmap.width(), pixmap.height()
        sx0 = (vx0 - dx) * iw / dw
        sx1 = (vx1 - dx) * iw / dw
        sy0 = (vy0 - dy) * ih / dh
        sy1 = (vy1 - dy) * ih / dh
        dpr = float(self.devicePixelRatioF() or 1.0)
        device_scale = (dw / max(1, iw)) * dpr
        # 放大到约 2.5 倍以上时按最近邻显示像素颗粒（类似 LR 的高倍检视），
        # 中低倍率用平滑插值，避免锯齿。
        painter.setRenderHint(QPainter.SmoothPixmapTransform, device_scale < 2.5)
        painter.drawPixmap(
            QRectF(vx0, vy0, vx1 - vx0, vy1 - vy0),
            pixmap,
            QRectF(sx0, sy0, sx1 - sx0, sy1 - sy0),
        )

    def _paint_detail(self, painter, dx, dy, dw, dh):
        """把高分辨率细节层画到底图的对应区域（只画视口可见部分）。"""
        if self._detail_pixmap is None or self._detail_src_rect is None:
            return
        iw, ih = self._image_size
        x0, y0, x1, y1 = self._detail_src_rect
        if x1 <= x0 or y1 <= y0:
            return
        sx0 = dx + x0 / iw * dw
        sy0 = dy + y0 / ih * dh
        sx1 = dx + x1 / iw * dw
        sy1 = dy + y1 / ih * dh
        tx0 = max(0.0, sx0)
        ty0 = max(0.0, sy0)
        tx1 = min(float(self.width()), sx1)
        ty1 = min(float(self.height()), sy1)
        # 裁剪到图片显示范围
        tx0 = max(tx0, float(dx)); ty0 = max(ty0, float(dy))
        tx1 = min(tx1, float(dx + dw)); ty1 = min(ty1, float(dy + dh))
        if tx1 <= tx0 or ty1 <= ty0:
            return
        pw, ph = self._detail_pixmap.width(), self._detail_pixmap.height()
        u0 = (tx0 - sx0) / (sx1 - sx0) * pw
        u1 = (tx1 - sx0) / (sx1 - sx0) * pw
        v0 = (ty0 - sy0) / (sy1 - sy0) * ph
        v1 = (ty1 - sy0) / (sy1 - sy0) * ph
        dpr = float(self.devicePixelRatioF() or 1.0)
        device_scale = (sx1 - sx0) * dpr / max(1.0, pw)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, device_scale < 2.5)
        painter.drawPixmap(
            QRectF(tx0, ty0, tx1 - tx0, ty1 - ty0),
            self._detail_pixmap,
            QRectF(u0, v0, u1 - u0, v1 - v0),
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#2b2b2b"))
        if self._pixmap is None or self._display_rect is None:
            painter.end()
            return
        self._paint_photo(painter, self._pixmap, "_fit_cache", "_fit_cache_key")

        dx, dy, dw, dh = self._display_rect
        self._paint_detail(painter, dx, dy, dw, dh)
        # 前后对比：分割线左侧改画原图，右侧保持当前调整结果
        if self._split_enabled and self._compare_pixmap is not None:
            split_x = dx + dw * self._split_ratio
            painter.save()
            painter.setClipRect(QRectF(dx, dy, max(0.0, split_x - dx), dh))
            self._paint_photo(
                painter, self._compare_pixmap,
                "_compare_fit_cache", "_compare_fit_cache_key",
            )
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 230), 2))
            painter.drawLine(QPointF(split_x, dy), QPointF(split_x, dy + dh))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 230)))
            painter.drawEllipse(QPointF(split_x, dy + dh / 2.0), 7.0, 7.0)

        self._paint_overlays(painter, dx, dy, dw, dh)
        painter.end()

    def _paint_overlays(self, painter, dx, dy, dw, dh):
        """在图片上叠加蒙版、套索、引导线、焦点标记与裁剪框（屏幕坐标）。"""
        # 蒙版叠加：把蒙版降采样成一张半透明 RGBA 图一次贴上去，
        # 不再逐格 drawRect（以前最多要画 9 万次，放大/拖动时会卡）
        if self._show_mask and self._mask is not None:
            mh, mw = self._mask.shape
            step = max(1, int(max(mw, mh) / 300))
            sub = np.clip(self._mask[::step, ::step], 0.0, 1.0)
            rgba = np.empty(sub.shape + (4,), dtype=np.uint8)
            rgba[:, :, 0] = 255
            rgba[:, :, 1] = 60
            rgba[:, :, 2] = 60
            rgba[:, :, 3] = (sub * 110.0).astype(np.uint8)
            rgba = np.ascontiguousarray(rgba)
            sh, sw = rgba.shape[:2]
            overlay = QImage(
                rgba.data, sw, sh, 4 * sw, QImage.Format_RGBA8888,
            )
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawImage(QRectF(dx, dy, dw, dh), overlay)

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

        # Upright 引导线（已画的 + 正在拖的）
        if self._guides or self._guide_start is not None:
            iw, ih = self._image_size
            sx, sy = dw / max(1, iw), dh / max(1, ih)

            def to_screen(px, py):
                return QPointF(dx + px * sx, dy + py * sy)

            painter.setRenderHint(QPainter.Antialiasing, True)
            for gx0, gy0, gx1, gy1 in self._guides:
                a = to_screen(gx0, gy0)
                b = to_screen(gx1, gy1)
                painter.setPen(QPen(QColor(255, 205, 70, 235), 2.2))
                painter.drawLine(a, b)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(QColor(255, 205, 70, 235)))
                for pt in (a, b):
                    painter.drawEllipse(pt, 4.0, 4.0)
            if self._guide_start is not None and self._guide_current is not None:
                a = to_screen(*self._guide_start)
                b = to_screen(*self._guide_current)
                painter.setPen(QPen(QColor(255, 205, 70, 235), 2.0, Qt.DashLine))
                painter.setBrush(Qt.NoBrush)
                painter.drawLine(a, b)

        # 镜头模糊的焦点标记：白圈 + 十字准星（黑色描边，亮暗背景都看得清）
        if self._focus_point is not None and self._image_size is not None:
            iw, ih = self._image_size
            sx, sy = dw / max(1, iw), dh / max(1, ih)
            fx = dx + self._focus_point[0] * sx
            fy = dy + self._focus_point[1] * sy
            center = QPointF(fx, fy)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 180), 4.2))
            painter.drawEllipse(center, 10.0, 10.0)
            painter.setPen(QPen(QColor(255, 255, 255, 245), 2.0))
            painter.drawEllipse(center, 10.0, 10.0)
            for color, width in ((QColor(0, 0, 0, 170), 3.6), (QColor(255, 255, 255, 240), 1.8)):
                painter.setPen(QPen(color, width))
                painter.drawLine(QPointF(fx - 16, fy), QPointF(fx - 5, fy))
                painter.drawLine(QPointF(fx + 5, fy), QPointF(fx + 16, fy))
                painter.drawLine(QPointF(fx, fy - 16), QPointF(fx, fy - 5))
                painter.drawLine(QPointF(fx, fy + 5), QPointF(fx, fy + 16))

        # 仿制图章：画笔圆环 + 取样点标记（天蓝十字）
        if self._tool == self.TOOL_CLONE and self._image_size is not None:
            painter.setRenderHint(QPainter.Antialiasing, True)
            if self._clone_cursor is not None:
                cu, cv = self._clone_cursor
                cx, cy = dx + cu * dw, dy + cv * dh
                r = max(2.5, self._clone_radius_norm * dw)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(0, 0, 0, 190), 3.0))
                painter.drawEllipse(QPointF(cx, cy), r, r)
                painter.setPen(QPen(QColor(255, 255, 255, 240), 1.4))
                painter.drawEllipse(QPointF(cx, cy), r, r)
                painter.setPen(QPen(QColor(255, 255, 255, 220), 1.2))
                painter.drawLine(QPointF(cx - 4, cy), QPointF(cx + 4, cy))
                painter.drawLine(QPointF(cx, cy - 4), QPointF(cx, cy + 4))
            if self._clone_source is not None:
                su, sv = self._clone_source
                if (self._clone_dragging and self._clone_live_offset is not None
                        and self._clone_cursor is not None):
                    su = self._clone_cursor[0] + self._clone_live_offset[0]
                    sv = self._clone_cursor[1] + self._clone_live_offset[1]
                px, py = dx + su * dw, dy + sv * dh
                ring = QColor(56, 189, 248, 240)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(QColor(0, 0, 0, 170), 3.6))
                painter.drawLine(QPointF(px - 10, py), QPointF(px + 10, py))
                painter.drawLine(QPointF(px, py - 10), QPointF(px, py + 10))
                painter.drawEllipse(QPointF(px, py), 9.0, 9.0)
                painter.setPen(QPen(ring, 1.8))
                painter.drawLine(QPointF(px - 10, py), QPointF(px + 10, py))
                painter.drawLine(QPointF(px, py - 10), QPointF(px, py + 10))
                painter.drawEllipse(QPointF(px, py), 9.0, 9.0)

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

    # ---------- 坐标换算 ----------

    def _norm_from_widget(self, widget_pos, clamp=False):
        """控件坐标 → 显示图归一化坐标 (0~1)；不在图上且不 clamp 时返回 None。"""
        if self._display_rect is None:
            return None
        dx, dy, dw, dh = self._display_rect
        u = (widget_pos.x() - dx) / max(1.0, float(dw))
        v = (widget_pos.y() - dy) / max(1.0, float(dh))
        if clamp:
            return (min(1.0, max(0.0, u)), min(1.0, max(0.0, v)))
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return (u, v)
        return None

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
        if event.button() == Qt.MiddleButton:
            # 鼠标中键拖动平移：仿制图章等工具下也能直接挪画面，不用切回鼠标模式
            if self._display_rect is None:
                return
            self._mid_panning = True
            self._mid_pan_start = (event.position().x(), event.position().y())
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() != Qt.LeftButton:
            return

        # 对比滑杆手柄优先于所有工具：鼠标模式（TOOL_ZOOM）在适应窗口时会提前返回、
        # 放大后又会先进入平移，之前手柄在竖屏/适应窗口下根本拖不动
        if self._split_handle_hit(event.position().x(), event.position().y()):
            self._split_dragging = True
            self.setCursor(Qt.SizeHorCursor)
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
        if self._tool == self.TOOL_FOCUS:
            self.focusPicked.emit(float(pos[0]), float(pos[1]))
            return
        if self._tool == self.TOOL_GUIDE:
            self._dragging = True
            self._guide_start = (float(pos[0]), float(pos[1]))
            self._guide_current = self._guide_start
            self._refresh_display()
            return
        if self._tool == self.TOOL_CLONE:
            norm = self._norm_from_widget(event.position(), clamp=True)
            if norm is None:
                return
            u, v = norm
            self._clone_cursor = norm
            if event.modifiers() & Qt.AltModifier:
                # Alt+点击：设置取样点，不落笔
                self.cloneSourcePicked.emit(u, v)
                self._refresh_display()
                return
            if self._clone_source is None:
                self.cloneNeedsSource.emit()
                self._refresh_display()
                return
            self._clone_dragging = True
            self._dragging = True
            self._clone_live_offset = None
            self.cloneStrokeStarted.emit(u, v)
            self._refresh_display()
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

        if self._mid_panning and self._mid_pan_start is not None:
            dx = event.position().x() - self._mid_pan_start[0]
            dy = event.position().y() - self._mid_pan_start[1]
            self._offset = (self._offset[0] + dx, self._offset[1] + dy)
            self._mid_pan_start = (event.position().x(), event.position().y())
            self._clamp_offset()
            self._refresh_display()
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
            if self._split_handle_hit(event.position().x(), event.position().y()):
                self.setCursor(Qt.SizeHorCursor)
            elif not self._crop_mode:
                if self._tool == self.TOOL_ZOOM:
                    self.setCursor(Qt.OpenHandCursor)
                elif self._tool == self.TOOL_NONE:
                    self.setCursor(Qt.ArrowCursor)

        if self._tool == self.TOOL_CLONE:
            if self._clone_dragging:
                norm = self._norm_from_widget(event.position(), clamp=True)
                if norm is not None:
                    self._clone_cursor = norm
                    self.cloneStrokeMoved.emit(norm[0], norm[1])
                    self._refresh_display()
            else:
                norm = self._norm_from_widget(event.position(), clamp=False)
                changed = norm != self._clone_cursor
                self._clone_cursor = norm
                if changed:
                    self._refresh_display()
            return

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
        if self._tool == self.TOOL_GUIDE:
            self._guide_current = (float(pos[0]), float(pos[1]))
            self._refresh_display()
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
        if self._mid_panning:
            self._mid_panning = False
            self._mid_pan_start = None
            if self._tool == self.TOOL_ZOOM:
                self.setCursor(Qt.OpenHandCursor)
            elif self._tool != self.TOOL_NONE and not self._crop_mode:
                self.setCursor(Qt.CrossCursor)
            return
        if self._split_dragging:
            self._split_dragging = False
            if self._tool == self.TOOL_ZOOM:
                self.setCursor(Qt.OpenHandCursor)
            return
        if self._tool == self.TOOL_CLONE:
            if self._clone_dragging:
                self._clone_dragging = False
                self._dragging = False
                self._clone_live_offset = None
                self.cloneStrokeFinished.emit()
                self._refresh_display()
            return
        if self._tool == self.TOOL_ZOOM and self._pan_dragging:
            self._pan_dragging = False
            self._pan_start = None
            self.setCursor(Qt.OpenHandCursor)
            return
        if self._crop_mode:
            self._crop_drag = None
            self._dragging = False
            return

        if self._tool == self.TOOL_GUIDE:
            start = self._guide_start
            pos = self._to_image_pos(event.position())
            if pos is not None:
                end = (float(pos[0]), float(pos[1]))
            else:
                end = self._guide_current
            self._guide_start = None
            self._guide_current = None
            self._dragging = False
            self._refresh_display()
            if start is not None and end is not None:
                length = math.hypot(end[0] - start[0], end[1] - start[1])
                if length >= 8.0:
                    self.guideDrawn.emit(start[0], start[1], end[0], end[1])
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

    def leaveEvent(self, event):
        super().leaveEvent(event)
        if (self._tool == self.TOOL_CLONE and self._clone_cursor is not None
                and not self._clone_dragging):
            self._clone_cursor = None
            self.update()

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
