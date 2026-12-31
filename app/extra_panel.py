"""扩展调色与几何变换面板（曲线 / 色阶 / 清晰度 / 去雾 / 自动色调 / 旋转翻转）。

以 mixin 形式挂到 MainWindow，复用主窗口的 _slider_row、_render、_snapshot 等；
参数统一保存在 self._extra 字典里，进历史、进配方，全部可撤销。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from engine.auto_tone import apply_auto_tone, estimate_auto_tone
from engine.clarity import apply_clarity
from engine.curves import apply_curves
from engine.dehaze import apply_dehaze
from engine.extra import (
    DEFAULT_EXTRA,
    IDENTITY_CURVE,
    describe_extra,
    normalize_curve_points,
    normalize_extra,
)
from engine.levels import apply_levels
from engine.preview import make_preview
from engine.transform import apply_transform, flip_mask, rotate_mask

from .adjust_slider import AdjustSlider
from .curve_widget import CurveWidget

CURVE_CHANNELS = (("RGB 主曲线", "master"), ("红色", "red"), ("绿色", "green"), ("蓝色", "blue"))
LEVEL_SPECS = (
    ("输入黑场", "in_black", 0, 240, 0),
    ("输入白场", "in_white", 15, 255, 255),
    ("中间调伽马", "gamma", 30, 300, 100),
    ("输出黑场", "out_black", 0, 255, 0),
    ("输出白场", "out_white", 0, 255, 255),
)


class ExtraPanelMixin:
    # ---------- 状态 ----------

    def _init_extra_state(self):
        self._extra = normalize_extra(None)
        self._auto_tone_params = None
        self._curve_channel = "master"
        self._curve_drag_start = None
        self._extra_drag_start = None
        self._extra_last = normalize_extra(None)

    def _current_extra(self):
        """从当前控件读出完整扩展参数（已归一化）。"""
        curves = {}
        for _label, channel in CURVE_CHANNELS:
            pts = self._curve_widgets[channel].points()
            if len(pts) > 2:
                curves[channel] = normalize_curve_points(pts)
        levels = None
        if any(self._level_sliders[k].value() != default
               for _name, k, _lo, _hi, default in LEVEL_SPECS):
            levels = [self._level_sliders[k].value() for _n, k, _l, _h, _d in LEVEL_SPECS]
        return normalize_extra({
            "curves": curves or None,
            "levels": levels,
            "clarity": self._clarity_slider.value(),
            "dehaze": self._dehaze_slider.value(),
            "auto_tone": self._auto_tone_params,
        })

    def _restore_extra(self, value):
        """把扩展参数写回所有控件，不触发渲染（撤销/配方/重置用）。"""
        spec = normalize_extra(value)
        self._extra = spec
        self._auto_tone_params = spec["auto_tone"]
        curves = spec["curves"] or {}
        for _label, channel in CURVE_CHANNELS:
            self._curve_widgets[channel].set_points(curves.get(channel, IDENTITY_CURVE))
        self._curve_channel_combo.blockSignals(True)
        self._curve_channel_combo.setCurrentIndex(
            next(i for i, (_n, c) in enumerate(CURVE_CHANNELS) if c == self._curve_channel)
        )
        self._curve_channel_combo.blockSignals(False)

        levels = spec["levels"] or [default for _n, _k, _l, _h, default in LEVEL_SPECS]
        for name, key, _low, _high, _default in LEVEL_SPECS:
            slider = self._level_sliders[key]
            slider.blockSignals(True)
            slider.setValue(levels[[k for _n, k, _l, _h, _d in LEVEL_SPECS].index(key)])
            slider.blockSignals(False)
            self._level_labels[key].setText(str(slider.value()))

        for key, slider, label in (
            ("clarity", self._clarity_slider, self._clarity_label),
            ("dehaze", self._dehaze_slider, self._dehaze_label),
        ):
            slider.blockSignals(True)
            slider.setValue(spec[key])
            slider.blockSignals(False)
            label.setText(f"{spec[key]}%")
        self._auto_tone_label.setText(
            "已启用（可撤销）" if self._auto_tone_params is not None else "未启用"
        )
        self._extra_last = spec

    @staticmethod
    def _describe_extra_change(old, new):
        return describe_extra(old, new)

    # ---------- 界面 ----------

    def _build_basic_extra_sliders(self, basic_layout):
        """把清晰度与去雾滑杆追加到「基础」分组的锐化之后。"""
        self._clarity_slider = AdjustSlider(Qt.Horizontal)
        self._clarity_slider.setRange(0, 100)
        self._clarity_slider.setValue(0)
        self._clarity_label = QLabel("0%")
        self._clarity_slider.valueChanged.connect(
            lambda v: self._on_extra_slider_changed(v, "clarity")
        )
        self._clarity_slider.sliderPressed.connect(self._on_extra_pressed)
        self._clarity_slider.sliderReleased.connect(self._on_extra_released)
        basic_layout.addLayout(self._slider_row("清晰度", self._clarity_slider, self._clarity_label))

        self._dehaze_slider = AdjustSlider(Qt.Horizontal)
        self._dehaze_slider.setRange(0, 100)
        self._dehaze_slider.setValue(0)
        self._dehaze_label = QLabel("0%")
        self._dehaze_slider.valueChanged.connect(
            lambda v: self._on_extra_slider_changed(v, "dehaze")
        )
        self._dehaze_slider.sliderPressed.connect(self._on_extra_pressed)
        self._dehaze_slider.sliderReleased.connect(self._on_extra_released)
        basic_layout.addLayout(self._slider_row("去雾", self._dehaze_slider, self._dehaze_label))

    def _build_extra_controls(self, adjust_layout):
        """把曲线与色阶分组加到调整页底部。"""
        # 曲线
        curve_group = QGroupBox("曲线")
        self._curve_group = curve_group
        curve_layout = QVBoxLayout(curve_group)
        curve_header = QHBoxLayout()
        curve_header.addWidget(QLabel("通道"))
        self._curve_channel_combo = QComboBox()
        for label, _key in CURVE_CHANNELS:
            self._curve_channel_combo.addItem(label)
        self._curve_channel_combo.currentIndexChanged.connect(self._on_curve_channel_changed)
        curve_header.addWidget(self._curve_channel_combo, stretch=1)
        curve_layout.addLayout(curve_header)

        self._curve_widgets = {}
        for _label, key in CURVE_CHANNELS:
            widget = CurveWidget()
            widget.setVisible(key == self._curve_channel)
            widget.curveDragStarted.connect(self._on_curve_pressed)
            widget.curveChanged.connect(self._on_curve_changed)
            widget.curveDragFinished.connect(self._on_curve_released)
            self._curve_widgets[key] = widget
            curve_layout.addWidget(widget)

        curve_buttons = QHBoxLayout()
        self._curve_reset_channel = QPushButton("此通道归零")
        self._curve_reset_channel.clicked.connect(self._reset_current_curve)
        self._curve_reset_all = QPushButton("全部归零")
        self._curve_reset_all.clicked.connect(self._reset_all_curves)
        curve_buttons.addWidget(self._curve_reset_channel)
        curve_buttons.addWidget(self._curve_reset_all)
        curve_layout.addLayout(curve_buttons)
        curve_hint = QLabel("拖动控制点调整；双击空白加控制点，双击或右键点删除。")
        curve_hint.setStyleSheet("color: #888;")
        curve_hint.setWordWrap(True)
        curve_layout.addWidget(curve_hint)
        adjust_layout.addWidget(curve_group)

        # 色阶
        levels_group = QGroupBox("色阶")
        self._levels_group = levels_group
        levels_layout = QVBoxLayout(levels_group)
        self._level_sliders = {}
        self._level_labels = {}
        for name, key, low, high, default in LEVEL_SPECS:
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            label = QLabel(str(default))
            slider.valueChanged.connect(
                lambda v, k=key: self._on_extra_slider_changed(v, k)
            )
            slider.sliderPressed.connect(self._on_extra_pressed)
            slider.sliderReleased.connect(self._on_extra_released)
            self._level_sliders[key] = slider
            self._level_labels[key] = label
            levels_layout.addLayout(self._slider_row(name, slider, label))
        self._reset_levels_button = QPushButton("色阶归零")
        self._reset_levels_button.clicked.connect(self._reset_levels)
        levels_layout.addWidget(self._reset_levels_button)
        adjust_layout.addWidget(levels_group)

    def _build_auto_tone_group(self, adjust_layout):
        """把「自动色调」加到一键白平衡之后、基础之前。"""
        tone_group = QGroupBox("自动色调")
        self._tone_group = tone_group
        self._auto_tone_group = tone_group
        tone_layout = QVBoxLayout(tone_group)
        auto_row = QHBoxLayout()
        self._auto_tone_button = QPushButton("自动色调")
        self._auto_tone_button.setToolTip("按画面统计自动拉伸对比度、校正伽马与轻微偏色")
        self._auto_tone_button.clicked.connect(self._on_auto_tone)
        self._clear_auto_tone_button = QPushButton("清除")
        self._clear_auto_tone_button.clicked.connect(self._clear_auto_tone)
        self._auto_tone_label = QLabel("未启用")
        auto_row.addWidget(self._auto_tone_button)
        auto_row.addWidget(self._clear_auto_tone_button)
        auto_row.addWidget(self._auto_tone_label, stretch=1)
        tone_layout.addLayout(auto_row)
        adjust_layout.addWidget(tone_group)

    def _build_transform_controls(self, crop_layout):
        """把旋转/翻转分组加到裁剪页。"""
        # 旋转与翻转
        transform_group = QGroupBox("旋转与翻转")
        self._transform_group = transform_group
        transform_layout = QVBoxLayout(transform_group)
        # 两行两列排布，避免四个按钮挤在一行把卡片撑宽
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self._rotate_left_button = QPushButton("向左 90°")
        self._rotate_right_button = QPushButton("向右 90°")
        self._rotate_180_button = QPushButton("旋转 180°")
        self._flip_h_button = QPushButton("水平翻转")
        for index, (button, callback) in enumerate((
            (self._rotate_left_button, lambda: self._on_image_transform(270, False)),
            (self._rotate_right_button, lambda: self._on_image_transform(90, False)),
            (self._rotate_180_button, lambda: self._on_image_transform(180, False)),
            (self._flip_h_button, lambda: self._on_image_transform(0, True)),
        )):
            button.clicked.connect(callback)
            grid.addWidget(button, index // 2, index % 2)
        transform_layout.addLayout(grid)
        transform_hint = QLabel("直接改变底图方向，蒙版同步跟着变换，可 Ctrl+Z 撤销。")
        transform_hint.setStyleSheet("color: #888;")
        transform_hint.setWordWrap(True)
        transform_layout.addWidget(transform_hint)
        crop_layout.addWidget(transform_group)

    def _sync_curve_histogram(self):
        """把当前画面的亮度直方图画在曲线控件背景上。"""
        img = getattr(self, "_current", None) or getattr(self, "_original", None)
        if img is None:
            return
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        luma = (arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8).ravel()
        hist = np.bincount(luma, minlength=256).astype(np.float32)
        for widget in self._curve_widgets.values():
            widget.set_histogram(hist)

    # ---------- 曲线交互 ----------

    def _on_curve_channel_changed(self, index):
        if index < 0 or index >= len(CURVE_CHANNELS):
            return
        self._curve_channel = CURVE_CHANNELS[index][1]
        for key, widget in self._curve_widgets.items():
            widget.setVisible(key == self._curve_channel)

    def _on_curve_pressed(self):
        self._curve_drag_start = self._current_extra()
        self._interacting = True

    def _on_curve_changed(self):
        if self._interacting:
            self._request_render()
        else:
            old = self._extra_last
            new = self._current_extra()
            self._extra_last = new
            self._render()
            label = self._describe_extra_change(old, new)
            if label:
                self._snapshot(label)

    def _on_curve_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        old = self._curve_drag_start
        self._curve_drag_start = None
        new = self._current_extra()
        self._extra_last = new
        label = self._describe_extra_change(old, new)
        if label:
            self._snapshot(label)

    def _reset_current_curve(self):
        old = self._current_extra()
        self._curve_widgets[self._curve_channel].set_points(IDENTITY_CURVE)
        self._render()
        new = self._current_extra()
        self._extra_last = new
        self._snapshot(self._describe_extra_change(old, new) or "曲线归零")

    def _reset_all_curves(self):
        old = self._current_extra()
        for widget in self._curve_widgets.values():
            widget.set_points(IDENTITY_CURVE)
        self._render()
        new = self._current_extra()
        self._extra_last = new
        self._snapshot(self._describe_extra_change(old, new) or "曲线全部归零")

    # ---------- 色阶 / 清晰度 / 去雾 ----------

    def _on_extra_pressed(self):
        self._extra_drag_start = self._current_extra()
        self._interacting = True

    def _on_extra_slider_changed(self, value, key):
        if key == "clarity":
            self._clarity_label.setText(f"{value}%")
        elif key == "dehaze":
            self._dehaze_label.setText(f"{value}%")
        elif key in self._level_labels:
            self._level_labels[key].setText(str(value))
        if self._interacting:
            self._request_render()
            return
        # 键盘方向键没有 pressed/released，直接记一步
        old = self._extra_last
        new = self._current_extra()
        self._extra_last = new
        self._render()
        label = self._describe_extra_change(old, new)
        if label:
            self._snapshot(label)

    def _on_extra_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        old = self._extra_drag_start
        self._extra_drag_start = None
        new = self._current_extra()
        self._extra_last = new
        label = self._describe_extra_change(old, new)
        if label:
            self._snapshot(label)

    def _reset_levels(self):
        old = self._current_extra()
        for _name, key, _low, _high, default in LEVEL_SPECS:
            slider = self._level_sliders[key]
            slider.blockSignals(True)
            slider.setValue(default)
            slider.blockSignals(False)
            self._level_labels[key].setText(str(default))
        self._render()
        new = self._current_extra()
        self._extra_last = new
        self._snapshot(self._describe_extra_change(old, new) or "色阶归零")

    def _on_auto_tone(self):
        if self._original is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return
        old = self._current_extra()
        self._auto_tone_params = estimate_auto_tone(self._original)
        self._auto_tone_label.setText("已启用（可撤销）")
        self._render()
        new = self._current_extra()
        self._extra_last = new
        self._snapshot(self._describe_extra_change(old, new) or "自动色调")
        self.statusBar().showMessage("已应用自动色调（可 Ctrl+Z 撤销）")

    def _clear_auto_tone(self):
        if self._auto_tone_params is None:
            return
        old = self._current_extra()
        self._auto_tone_params = None
        self._auto_tone_label.setText("未启用")
        self._render()
        new = self._current_extra()
        self._extra_last = new
        self._snapshot(self._describe_extra_change(old, new) or "清除自动色调")

    # ---------- 旋转与水平翻转 ----------

    def _on_image_transform(self, degrees, flip_h=False):
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return
        if self._crop_button.isChecked():
            self._crop_button.setChecked(False)
            self._canvas.stop_crop()
        try:
            # 蒙版跟随预览图尺寸旋转/翻转（全分辨率蒙版无需保存）
            new_full, _ = apply_transform(self._original_full, degrees, flip_h)
            self._original_full = new_full
            self._original = make_preview(new_full)
            self._original_fast = make_preview(new_full, max_edge=700)
            if self._mask_layers:
                # 所有蒙版层同步变换，保持各层与画面的位置对应
                for layer in self._mask_layers:
                    if layer.mask is None:
                        continue
                    m = rotate_mask(layer.mask, degrees)
                    if flip_h:
                        m = flip_mask(m)
                    layer.mask = np.ascontiguousarray(m, dtype=np.float32)
                active = self._active_mask_layer()
                self._canvas.set_mask(active.mask if active is not None else None)
                self._refresh_mask_list()
            else:
                # 兼容直接写在画布上的单蒙版
                mask = self._canvas.mask()
                if mask is not None:
                    m = rotate_mask(mask, degrees)
                    if flip_h:
                        m = flip_mask(m)
                    self._canvas.set_mask(np.ascontiguousarray(m, dtype=np.float32))
            self._ai_points = []
            self._ai_image_id = None
            if self._split_compare_ref is not None:
                self._split_compare_ref = None
            self._canvas.reset_zoom()
        except Exception as e:
            QMessageBox.warning(self, "变换失败", str(e))
            return
        action = "水平翻转" if flip_h else f"旋转 {degrees}°"
        self._snapshot(f"{action} → {new_full.width}×{new_full.height}", force=True)
        self._render()
        self.statusBar().showMessage(f"已{action}（可 Ctrl+Z 撤销）")

    # ---------- 渲染链钩子 ----------

    def _apply_extra_before(self, image):
        """基础调色之前：自动色调、去雾。"""
        extra = self._current_extra()
        if extra["auto_tone"] is not None:
            image = apply_auto_tone(image, extra["auto_tone"])
        if extra["dehaze"] > 0:
            image = apply_dehaze(image, extra["dehaze"])
        return image

    def _apply_extra_after(self, image):
        """HSL 之后、LUT 之前：清晰度、色阶、曲线。"""
        extra = self._current_extra()
        if extra["clarity"] > 0:
            image = apply_clarity(image, extra["clarity"])
        if extra["levels"] is not None:
            image = apply_levels(image, extra["levels"])
        if extra["curves"] is not None:
            image = apply_curves(image, extra["curves"])
        return image
