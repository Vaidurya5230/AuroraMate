"""仿制图章（Clone Stamp）面板与交互逻辑（app 层 mixin）。

仿照 Photoshop 的仿制图章：
- 切到「修饰」分页即进入仿制工具；按住 Alt 在画面上点击设置取样点，
  再在要覆盖的位置按住左键拖动，取样区域按相同偏移跟随画笔。
- 拖动时在预览图上实时显示效果；松手后把这一笔按同样的位置/半径/偏移
  写入全分辨率底图（以及预览、低清底图），并入历史（可 Ctrl+Z 撤销）。
- 启用镜头校正 / Upright 时，落点与取样点会按几何逆变换映射回底图坐标，
  镜头暗角校正的位置差异也会补偿，让成片和预览看到的一致。
- 画布工具只负责收集鼠标轨迹与显示标记，所有修改底图的工作在这里完成。
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from engine.clone_stamp import (
    DEFAULT_HARDNESS,
    DEFAULT_OPACITY,
    DEFAULT_SIZE,
    MAX_BRUSH_SIZE,
    MIN_BRUSH_SIZE,
    paint_clone_stroke,
)
from engine.lens import lens_output_gain_norm, lens_output_to_source_norm
from engine.upright import has_transform, output_to_source_point

from .adjust_slider import AdjustSlider
from .canvas import PhotoCanvas

log = logging.getLogger(__name__)

CLONE_CHECKED_STYLE = (
    "QPushButton:checked { background-color: #2f3640; color: #ffffff; "
    "border: 1px solid #1e232b; }"
)


class CloneStampMixin:
    # ---------- 初始化与界面 ----------

    def _init_clone_state(self):
        """仿制图章的状态（不依赖界面控件，可在 build 前调用）。"""
        self._clone_source = None        # 取样点（显示图归一化坐标 (u, v)）
        self._clone_offset = None        # 对齐模式下沿用的取样偏移 (du, dv)
        self._clone_stroke_active = False
        self._clone_stroke_points = []   # 当前这一笔经过的归一化坐标
        self._clone_stroke_offset = (0.0, 0.0)
        self._clone_live_source = None   # 本次拖动取样/预览用的起始画面
        self._clone_tab_index = -1

    def _build_clone_page(self):
        """构建右侧「修饰」分页（仿制图章）；返回分页索引，并记录为最后一个普通页。"""
        page = QWidget()
        layout = QVBoxLayout(page)

        group = QGroupBox("仿制图章")
        self._clone_group = group
        gl = QVBoxLayout(group)

        self._clone_tool_button = QPushButton("启用仿制图章")
        self._clone_tool_button.setCheckable(True)
        self._clone_tool_button.setStyleSheet(CLONE_CHECKED_STYLE)
        self._clone_tool_button.setToolTip(
            "勾选后在画面上按住 Alt 点击设置取样点，再按住左键涂抹；\n"
            "取消勾选回到移动画面模式（滚轮缩放、左键拖动平移）"
        )
        self._clone_tool_button.clicked.connect(self._on_clone_tool_clicked)
        gl.addWidget(self._clone_tool_button)

        desc = QLabel(
            "按住 Alt 点击画面设置取样点（蓝色十字），然后在要覆盖的位置按住左键拖动，"
            "取样区域会按同样偏移跟随画笔。"
        )
        desc.setWordWrap(True)
        gl.addWidget(desc)

        self._clone_source_label = QLabel("取样点：未设置")
        self._clone_source_label.setStyleSheet("color: #888;")
        gl.addWidget(self._clone_source_label)

        self._clone_sliders = {}
        self._clone_labels = {}
        for name, key, low, high, default, suffix in (
            ("画笔大小", "size", MIN_BRUSH_SIZE, MAX_BRUSH_SIZE, DEFAULT_SIZE, " px"),
            ("边缘硬度", "hardness", 0, 100, DEFAULT_HARDNESS, "%"),
            ("不透明度", "opacity", 1, 100, DEFAULT_OPACITY, "%"),
        ):
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            label = QLabel(f"{default}{suffix}")
            label.setMinimumWidth(52)
            slider.valueChanged.connect(
                lambda value, k=key, s=suffix: self._on_clone_slider_changed(k, value, s)
            )
            self._clone_sliders[key] = slider
            self._clone_labels[key] = label
            gl.addLayout(self._slider_row(name, slider, label))

        self._clone_aligned_check = QCheckBox("对齐（多次涂抹沿用同一偏移）")
        self._clone_aligned_check.setChecked(True)
        self._clone_aligned_check.setToolTip(
            "勾选：松开后换位置再涂仍沿用上一次的取样偏移（Photoshop 默认）；\n"
            "取消：每一笔都重新从取样点开始取样"
        )
        self._clone_aligned_check.toggled.connect(
            lambda _checked: self._update_clone_source_label()
        )
        gl.addWidget(self._clone_aligned_check)

        row = QHBoxLayout()
        self._clone_clear_source_button = QPushButton("清除取样点")
        self._clone_clear_source_button.clicked.connect(self._on_clear_clone_source)
        row.addWidget(self._clone_clear_source_button)
        row.addStretch()
        gl.addLayout(row)

        hint = QLabel(
            "取样来自当前底图，调色、滤镜和导出会叠加在仿制结果上；每涂一笔记一步历史，"
            "可 Ctrl+Z 撤销。滚轮缩放，按住鼠标中键拖动可平移画面。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        gl.addWidget(hint)
        layout.addWidget(group)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self._clone_tab_index = self._tabs.addTab(scroll, "修饰")
        self._update_clone_source_label()
        return self._clone_tab_index

    # ---------- 控件状态 ----------

    def _clone_params(self):
        """当前工具参数 (直径全分辨率像素, 硬度 0~100, 不透明度 1~100)。"""
        sliders = getattr(self, "_clone_sliders", {})
        try:
            size = int(sliders["size"].value())
            hardness = int(sliders["hardness"].value())
            opacity = int(sliders["opacity"].value())
        except Exception:
            return DEFAULT_SIZE, DEFAULT_HARDNESS, DEFAULT_OPACITY
        return size, hardness, opacity

    def _clone_radius_norm(self):
        """笔刷半径相对显示图宽度的比例（画笔粗细按原图全分辨率像素定义）。"""
        size, _hardness, _opacity = self._clone_params()
        full = getattr(self, "_original_full", None)
        full_w = full.width if full is not None else 0
        if full_w <= 0:
            return 0.01
        return (size / 2.0) / float(full_w)

    def _sync_clone_brush(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_radius(self._clone_radius_norm())

    def _on_clone_slider_changed(self, key, value, suffix):
        label = getattr(self, "_clone_labels", {}).get(key)
        if label is not None:
            label.setText(f"{int(value)}{suffix}")
        if key == "size":
            self._sync_clone_brush()

    def _on_clone_tool_clicked(self, checked):
        if checked:
            self._select_tool(PhotoCanvas.TOOL_CLONE)
        else:
            self._select_tool(PhotoCanvas.TOOL_ZOOM)

    def _update_clone_source_label(self):
        label = getattr(self, "_clone_source_label", None)
        if label is None:
            return
        source = getattr(self, "_clone_source", None)
        if source is None:
            label.setText("取样点：未设置")
            return
        check = getattr(self, "_clone_aligned_check", None)
        aligned = True if check is None else bool(check.isChecked())
        u, v = source
        suffix = " · 对齐" if aligned else ""
        label.setText(f"取样点：已设置（横向 {u * 100:.0f}%，纵向 {v * 100:.0f}%）{suffix}")

    def _reset_clone_state(self, clear_source=True):
        """换图/裁剪/旋转/重解码后重置仿制状态（默认连取样点一起清掉）。"""
        self._clone_stroke_active = False
        self._clone_stroke_points = []
        self._clone_stroke_offset = (0.0, 0.0)
        self._clone_live_source = None
        if clear_source:
            self._clone_source = None
            self._clone_offset = None
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_live_offset(None)
            if clear_source:
                canvas.set_clone_source(None, None)
        self._update_clone_source_label()
        self._sync_clone_brush()

    # ---------- 取样与笔画 ----------

    def _on_clone_source_picked(self, u, v):
        self._clone_source = (float(u), float(v))
        self._clone_offset = None  # 重新取样后，对齐偏移从下一笔重新确定
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_source(u, v)
        self._update_clone_source_label()
        self.statusBar().showMessage(
            f"已设置仿制取样点（横向 {u * 100:.0f}%，纵向 {v * 100:.0f}%）："
            "在目标位置按住左键拖动涂抹"
        )

    def _on_clone_needs_source(self):
        self.statusBar().showMessage("仿制图章：请先按住 Alt 点击画面，设置要取样的位置")

    def _on_clear_clone_source(self):
        self._clone_source = None
        self._clone_offset = None
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_source(None, None)
        self._update_clone_source_label()
        self.statusBar().showMessage("已清除仿制取样点")

    def _on_clone_stroke_started(self, u, v):
        if self._original is None or self._original_full is None:
            self._clone_stroke_active = False
            return
        source = self._clone_source
        if source is None:
            self._clone_stroke_active = False
            return
        check = getattr(self, "_clone_aligned_check", None)
        aligned = True if check is None else bool(check.isChecked())
        if aligned and self._clone_offset is not None:
            du, dv = self._clone_offset
        else:
            du, dv = source[0] - u, source[1] - v
            if aligned:
                self._clone_offset = (du, dv)
        self._clone_stroke_offset = (float(du), float(dv))
        self._clone_stroke_points = [(float(u), float(v))]
        self._clone_stroke_active = True
        self._clone_live_source = (
            self._current if getattr(self, "_current", None) is not None else self._original
        )
        self._invalidate_detail()
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_live_offset(du, dv)
        self._update_clone_preview()

    def _on_clone_stroke_moved(self, u, v):
        if not self._clone_stroke_active or not self._clone_stroke_points:
            return
        source = self._clone_live_source
        if source is not None:
            w, h = source.size
            last = self._clone_stroke_points[-1]
            # 低于 0.35 个预览像素的抖动不记录，减少重复计算
            if abs(u - last[0]) * w < 0.35 and abs(v - last[1]) * h < 0.35:
                return
        self._clone_stroke_points.append((float(u), float(v)))
        self._update_clone_preview()

    def _update_clone_preview(self):
        """按住拖动时，在当前预览画面上实时叠出这一笔的效果。"""
        src_img = self._clone_live_source
        if src_img is None or not self._clone_stroke_points:
            return
        w, h = src_img.size
        size, hardness, opacity = self._clone_params()
        fs = getattr(self, "_original_full", None)
        full_w = fs.width if fs is not None else w
        radius_px = max(0.5, (size / 2.0) / float(max(1, full_w)) * w)
        du, dv = self._clone_stroke_offset
        offset_px = (du * w, dv * h)
        points_px = [(u * w, v * h) for u, v in self._clone_stroke_points]
        try:
            live = paint_clone_stroke(
                src_img, points_px, radius_px, offset_px,
                hardness=hardness, opacity=opacity,
            )
        except Exception:
            log.exception("仿制图章预览失败")
            return
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_preview_image(live)

    def _on_clone_stroke_finished(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_clone_live_offset(None)
        if not getattr(self, "_clone_stroke_active", False):
            return
        self._clone_stroke_active = False
        if self._original_full is None or self._original is None:
            return
        points = self._clone_stroke_points
        self._clone_stroke_points = []
        if not points:
            return
        size, hardness, opacity = self._clone_params()
        u0, v0 = points[0]
        du, dv = self._clone_stroke_offset
        try:
            base_points = [self._clone_map_point(u, v) for u, v in points]
            base_t0 = base_points[0]
            base_src = self._clone_map_point(u0 + du, v0 + dv)
            base_offset = (base_src[0] - base_t0[0], base_src[1] - base_t0[1])
            gain = self._clone_gain_ratio(u0, v0, u0 + du, v0 + dv)
            radius_norm = (size / 2.0) / float(max(1, self._original_full.width))
            new_full = self._clone_paint_base(
                self._original_full, base_points, radius_norm, base_offset,
                hardness, opacity, gain,
            )
            new_preview = self._clone_paint_base(
                self._original, base_points, radius_norm, base_offset,
                hardness, opacity, gain,
            )
            new_fast = (
                self._clone_paint_base(
                    self._original_fast, base_points, radius_norm, base_offset,
                    hardness, opacity, gain,
                )
                if self._original_fast is not None else None
            )
        except Exception as e:
            log.exception("仿制图章写入底图失败")
            self.statusBar().showMessage(f"仿制图章失败：{e}")
            self._render()
            return

        self._original_full = new_full
        self._original = new_preview
        if new_fast is not None:
            self._original_fast = new_fast
        self._invalidate_depth_state(clear_focus=False)  # 画面内容变了，景深需重算
        self._ai_points = []
        self._ai_image_id = None
        if getattr(self, "_split_compare_ref", None) is not None:
            self._split_compare_ref = None
        self._geo_cache = []  # 底图变了，几何预处理缓存重新计算
        self._render()
        self._snapshot("仿制图章", force=True)
        self.statusBar().showMessage("已应用仿制图章（可 Ctrl+Z 撤销）")

    @staticmethod
    def _clone_paint_base(image, points_norm, radius_norm, offset_norm,
                          hardness, opacity, gain):
        w, h = image.size
        pts = [(u * w, v * h) for u, v in points_norm]
        radius_px = max(0.5, radius_norm * w)
        offset_px = (offset_norm[0] * w, offset_norm[1] * h)
        return paint_clone_stroke(
            image, pts, radius_px, offset_px,
            hardness=hardness, opacity=opacity, gain=gain,
        )

    def _clone_map_point(self, u, v):
        """显示图归一化坐标 → 底图（镜头校正 / Upright 之前）归一化坐标。"""
        full = getattr(self, "_original_full", None)
        if full is None:
            return float(u), float(v)
        extra = self._current_extra() or {}
        upright = extra.get("upright")
        lens = extra.get("lens")
        w, h = full.size
        if upright is not None and has_transform(upright):
            u, v = output_to_source_point(upright, u, v, w, h)
        if lens is not None:
            u, v = lens_output_to_source_norm(lens, w, h, u, v)
        return float(u), float(v)

    def _clone_gain_ratio(self, tu, tv, su, sv):
        """补偿镜头暗角校正的位置差异：取样处增益 / 落点处增益。"""
        full = getattr(self, "_original_full", None)
        if full is None:
            return 1.0
        extra = self._current_extra() or {}
        lens = extra.get("lens")
        if lens is None:
            return 1.0
        upright = extra.get("upright")
        w, h = full.size

        def lens_coords(u, v):
            if upright is not None and has_transform(upright):
                return output_to_source_point(upright, u, v, w, h)
            return u, v

        try:
            ls = lens_coords(su, sv)
            lt = lens_coords(tu, tv)
            gain_src = lens_output_gain_norm(lens, w, h, ls[0], ls[1])
            gain_dst = lens_output_gain_norm(lens, w, h, lt[0], lt[1])
        except Exception:
            return 1.0
        if gain_dst <= 1e-6:
            return 1.0
        ratio = gain_src / gain_dst
        return ratio if abs(ratio - 1.0) > 1e-3 else 1.0
