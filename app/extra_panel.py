"""扩展调色、几何变换与镜头模糊面板（曲线 / 色阶 / 清晰度 / 去雾 / 自动色调 / 旋转翻转 / Upright / 镜头模糊）。

以 mixin 形式挂到 MainWindow，复用主窗口的 _slider_row、_render、_snapshot 等；
参数统一保存在 self._extra 字典里，进历史、进配方，全部可撤销。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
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
from engine.lens_blur import (
    BOKEH_LABELS,
    BOKEH_SHAPES,
    DEFAULT_LENS_BLUR,
    normalize_lens_blur,
)
from engine.preview import make_preview
from engine.transform import apply_transform, flip_mask, rotate_mask
from engine.upright import (
    KV_SLIDER_SPAN,
    MAX_GUIDES,
    MAX_ZOOM,
    MIN_ZOOM,
    estimate_upright,
    normalize_upright,
    output_to_source_point,
    solve_from_guides,
    source_to_output_point,
)

from .adjust_slider import AdjustSlider
from .canvas import PhotoCanvas
from .curve_widget import CurveWidget

CURVE_CHANNELS = (("RGB 主曲线", "master"), ("红色", "red"), ("绿色", "green"), ("蓝色", "blue"))
UPRIGHT_MODE_LABELS = {
    "off": "关闭", "auto": "自动", "level": "水平", "vertical": "垂直",
    "full": "完全", "guided": "引导", "manual": "手动",
}
UPRIGHT_MODE_HINT = "自动：按画面中的水平/竖直线自动校正；引导：在画面上沿本应水平或竖直的线拖动画线（1~4 条）"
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
        # 镜头校正：导入的配置文件（系数）与页面上的强度滑块
        self._lens_profile = None
        self._lens_drag_start = None
        self._lens_last_values = (100, 100)
        # Upright 透视校正：滑杆数值 + 引导线（原图 0~1 坐标）+ 当前模式
        self._upright = None
        self._upright_guides = []
        self._upright_mode = "off"
        self._upright_drag_start = None
        # 镜头模糊（景深虚化）：焦点标记（归一化坐标）、取焦模式、查看深度图（仅界面状态）
        self._lens_blur_focus_point = None
        self._lens_blur_last_spec = None
        self._lens_blur_drag_start_spec = None
        self._lens_blur_show_depth = False
        self._pending_focus_point = None
        # 景深缓存：后台估算好后放这里；_depth_source_image 用对象身份判断是否过期
        self._depth_map = None
        self._depth_visual = None
        self._depth_kind = ""
        self._depth_source_image = None
        self._depth_geom_sig = None
        self._depth_worker = None
        self._depth_request_image = None
        self._depth_request_sig = None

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
        lens = None
        profile = getattr(self, "_lens_profile", None)
        if profile is not None:
            lens = dict(profile)
            sliders = getattr(self, "_lens_sliders", None)
            if sliders:
                lens["distortion_strength"] = sliders["distortion"].value()
                lens["vignette_strength"] = sliders["vignette"].value()
        return normalize_extra({
            "curves": curves or None,
            "levels": levels,
            "clarity": self._clarity_slider.value(),
            "dehaze": self._dehaze_slider.value(),
            "auto_tone": self._auto_tone_params,
            "lens": lens,
            "upright": self._current_upright(),
            "lens_blur": self._current_lens_blur(),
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
        self._lens_profile = spec["lens"]
        if hasattr(self, "_apply_lens_controls"):
            self._apply_lens_controls(spec["lens"])
        if hasattr(self, "_restore_upright_controls"):
            self._restore_upright_controls(spec["upright"])
        if hasattr(self, "_restore_lens_blur_controls"):
            self._restore_lens_blur_controls(spec["lens_blur"])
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

    # ---------- 镜头模糊（景深虚化，类 Lightroom Lens Blur） ----------

    @staticmethod
    def _lens_blur_value_text(key, value):
        if key == "focus":
            return f"{value:+d}" if value else "0"
        return f"{value}%"

    def _build_lens_blur_controls(self, parent_layout):
        """效果页里的「镜头模糊」分组（放在镜头校正下面）。"""
        group = QGroupBox("镜头模糊（景深虚化）")
        self._lens_blur_group = group
        layout = QVBoxLayout(group)
        self._lens_blur_status_label = QLabel("")
        self._lens_blur_status_label.setWordWrap(True)
        layout.addWidget(self._lens_blur_status_label)

        self._lens_blur_sliders = {}
        self._lens_blur_labels = {}
        for key, name, low, high, default, tip in (
            ("amount", "模糊量", 0, 100, 0, "虚化强度：越大失焦区域越模糊；0 表示关闭"),
            ("focus", "对焦位置", -100, 100, 0,
             "焦点所在的景深位置：负值对焦更远、正值更近；也可点「点击画面选择焦点」"),
            ("range", "对焦范围", 0, 100, DEFAULT_LENS_BLUR["range"],
             "清晰的景深范围：越大越清晰，越大越接近全景深"),
            ("highlights", "高光增强", 0, 100, DEFAULT_LENS_BLUR["highlights"],
             "让失焦的亮部（灯、反光、天空亮斑）按光斑形状形成更明显的光斑"),
        ):
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            slider.setToolTip(tip)
            label = QLabel(self._lens_blur_value_text(key, default))
            slider.valueChanged.connect(
                lambda value, k=key: self._on_lens_blur_slider_changed(k)
            )
            slider.sliderPressed.connect(self._on_lens_blur_pressed)
            slider.sliderReleased.connect(self._on_lens_blur_released)
            self._lens_blur_sliders[key] = slider
            self._lens_blur_labels[key] = label
            layout.addLayout(self._slider_row(name, slider, label))

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("光斑形状"))
        self._blur_shape_combo = QComboBox()
        for key in BOKEH_SHAPES:
            self._blur_shape_combo.addItem(BOKEH_LABELS[key], key)
        self._blur_shape_combo.setToolTip("失焦高光的光斑形状：圆形或 5~8 叶光圈多边形")
        self._blur_shape_combo.currentIndexChanged.connect(self._on_blur_shape_changed)
        shape_row.addWidget(self._blur_shape_combo, stretch=1)
        layout.addLayout(shape_row)

        action_row = QHBoxLayout()
        self._focus_pick_button = QPushButton("点击画面选择焦点")
        self._focus_pick_button.setCheckable(True)
        self._focus_pick_button.setToolTip(
            "开启后在画面上单击要对焦的位置，按该处的景深自动设置对焦位置"
        )
        self._focus_pick_button.toggled.connect(self._on_focus_pick_toggled)
        self._blur_viz_check = QCheckBox("查看深度图")
        self._blur_viz_check.setToolTip(
            "在画布上显示当前照片的景深图（亮=近，暗=远），只影响预览，不影响导出"
        )
        self._blur_viz_check.toggled.connect(self._on_blur_viz_toggled)
        action_row.addWidget(self._focus_pick_button)
        action_row.addWidget(self._blur_viz_check)
        layout.addLayout(action_row)

        self._clear_lens_blur_button = QPushButton("关闭镜头模糊")
        self._clear_lens_blur_button.clicked.connect(self._on_clear_lens_blur)
        layout.addWidget(self._clear_lens_blur_button)

        hint = QLabel(
            "按景深虚化失焦区域，清晰区保持原图像素。装有 AI 深度模型时用 AI 估算景深，"
            "未安装时用简易估算（可在「AI 功能」页一键安装）。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        layout.addWidget(hint)
        parent_layout.addWidget(group)
        self._restore_lens_blur_controls(None)

    def _current_lens_blur(self):
        """从当前控件读出镜头模糊参数（模糊量为 0 返回 None）。"""
        sliders = getattr(self, "_lens_blur_sliders", None)
        if not sliders:
            return None
        if sliders["amount"].value() <= 0:
            return None
        combo = getattr(self, "_blur_shape_combo", None)
        bokeh = combo.currentData() if combo is not None else "circle"
        return normalize_lens_blur({
            "amount": sliders["amount"].value(),
            "focus": sliders["focus"].value(),
            "range": sliders["range"].value(),
            "highlights": sliders["highlights"].value(),
            "bokeh": bokeh,
            "focus_point": getattr(self, "_lens_blur_focus_point", None),
        })

    def _restore_lens_blur_controls(self, value):
        """把镜头模糊参数写回控件（不触发渲染/信号）。"""
        sliders = getattr(self, "_lens_blur_sliders", None)
        if not sliders:
            return
        spec = normalize_lens_blur(value)
        data = spec or {
            "amount": 0, "focus": 0, "range": DEFAULT_LENS_BLUR["range"],
            "highlights": DEFAULT_LENS_BLUR["highlights"], "bokeh": "circle",
            "focus_point": None,
        }
        for key, slider in sliders.items():
            slider.blockSignals(True)
            slider.setValue(int(data.get(key, 0)))
            slider.blockSignals(False)
            self._lens_blur_labels[key].setText(
                self._lens_blur_value_text(key, int(slider.value()))
            )
        combo = getattr(self, "_blur_shape_combo", None)
        if combo is not None:
            index = combo.findData(data.get("bokeh") or "circle")
            combo.blockSignals(True)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        self._lens_blur_focus_point = spec["focus_point"] if spec is not None else None
        self._pending_focus_point = None
        self._lens_blur_last_spec = self._current_lens_blur()
        self._update_focus_marker()
        self._update_lens_blur_status()

    # ----- 景深缓存与后台估算 -----

    def _current_geom_sig(self):
        """当前底图几何变换（镜头校正 + Upright）的签名；变了景深要重算。"""
        import json

        extra = self._current_extra()
        return json.dumps(
            [extra.get("lens"), extra.get("upright")], sort_keys=True, default=str
        )

    def _depth_cache_valid(self):
        original = getattr(self, "_original", None)
        if (self._depth_map is None or original is None
                or self._depth_source_image is not original):
            return False
        try:
            return self._depth_geom_sig == self._current_geom_sig()
        except Exception:
            return False

    def _preview_depth_map(self):
        """当前预览可用的景深图；没有或已过期返回 None。"""
        return self._depth_map if self._depth_cache_valid() else None

    def _invalidate_depth_state(self, clear_focus=True):
        """底图或底图几何变化后调用：丢弃景深缓存、在途请求（可选清焦点标记）。"""
        self._depth_map = None
        self._depth_visual = None
        self._depth_kind = ""
        self._depth_source_image = None
        self._depth_geom_sig = None
        self._depth_request_image = None
        self._depth_request_sig = None
        if clear_focus:
            self._lens_blur_focus_point = None
            self._pending_focus_point = None
        self._update_focus_marker()
        self._update_lens_blur_status()

    def _needs_depth(self):
        """当前是否需要景深图：镜头模糊启用中，或正在查看深度图。"""
        if getattr(self, "_original", None) is None:
            return False
        if getattr(self, "_lens_blur_show_depth", False):
            return True
        return self._current_lens_blur() is not None

    def _request_depth_async(self):
        """后台估算当前预览图的景深（含镜头校正/Upright 几何），完成后自动重绘。"""
        original = getattr(self, "_original", None)
        if original is None:
            return
        worker = getattr(self, "_depth_worker", None)
        if worker is not None and worker.isRunning():
            # 已有任务在跑：记下最新请求，它结束后若仍需要会自动补算
            self._depth_request_image = original
            self._depth_request_sig = self._current_geom_sig()
            return
        extra = self._current_extra()
        sig = self._current_geom_sig()
        from .ai_workers import DepthWorker

        worker = DepthWorker(
            original.copy(), lens=extra.get("lens"), upright=extra.get("upright"),
            geom_sig=sig, parent=self,
        )
        worker.finishedWithDepth.connect(self._on_depth_ready)
        worker.failed.connect(self._on_depth_failed)
        self._depth_worker = worker
        self._depth_request_image = original
        self._depth_request_sig = sig
        self._update_lens_blur_status()
        worker.start()

    def _on_depth_ready(self, depth, source, sig):
        worker = getattr(self, "_depth_worker", None)
        self._depth_worker = None
        if worker is not None:
            worker.deleteLater()
        original = getattr(self, "_original", None)
        fresh = (
            original is not None
            and self._depth_request_image is original
            and self._depth_request_sig == sig
            and self._current_geom_sig() == sig
        )
        if fresh:
            self._depth_map = depth
            self._depth_source_image = original
            self._depth_geom_sig = sig
            self._depth_kind = source or "heuristic"
            self._depth_visual = None
            self._apply_pending_focus(depth)
            self._update_lens_blur_status()
            self._render()
        elif self._needs_depth():
            QTimer.singleShot(0, self._request_depth_async)

    def _on_depth_failed(self, message, sig):
        worker = getattr(self, "_depth_worker", None)
        self._depth_worker = None
        if worker is not None:
            worker.deleteLater()
        self._pending_focus_point = None
        self._update_lens_blur_status(message)
        if self._original is not None:
            self._render()

    def _update_lens_blur_status(self, error=""):
        label = getattr(self, "_lens_blur_status_label", None)
        if label is None:
            return
        active = self._current_lens_blur() is not None
        if error:
            text = f"景深估算失败：{error}"
        elif not active:
            text = "未启用：调高「模糊量」开始（按景深虚化失焦区域）"
        elif self._preview_depth_map() is not None:
            if self._depth_kind == "ai":
                text = "已启用 · 景深来源：AI 深度模型"
            else:
                text = "已启用 · 景深来源：简易估算（安装 AI 深度模型后更准确）"
        else:
            text = "已启用 · 正在估算景深…"
        if label.text() != text:
            label.setText(text)

    @staticmethod
    def _depth_at(point, depth):
        height, width = depth.shape[:2]
        x = min(width - 1, max(0, int(round(point[0] * (width - 1)))))
        y = min(height - 1, max(0, int(round(point[1] * (height - 1)))))
        patch = depth[max(0, y - 2):min(height, y + 3), max(0, x - 2):min(width, x + 3)]
        return float(np.mean(patch))

    def _set_focus_from_depth(self, point, depth):
        """按点击位置处的景深值反推对焦位置滑杆（焦点中心 = 0.5 + focus/200）。"""
        value = self._depth_at(point, depth)
        focus = int(round(max(-1.0, min(1.0, (value - 0.5) * 2.0)) * 100))
        slider = self._lens_blur_sliders["focus"]
        slider.blockSignals(True)
        slider.setValue(focus)
        slider.blockSignals(False)
        self._lens_blur_labels["focus"].setText(
            self._lens_blur_value_text("focus", focus)
        )

    def _apply_pending_focus(self, depth):
        point = getattr(self, "_pending_focus_point", None)
        if point is None or not self._lens_blur_sliders:
            return
        self._pending_focus_point = None
        self._set_focus_from_depth(point, depth)
        self._lens_blur_last_spec = self._current_lens_blur()
        # 把自动算出的对焦位置写回当前历史步骤，撤销后再重做不会丢掉对焦值
        index = getattr(self, "_history_index", -1)
        history = getattr(self, "_history", None)
        if history and 0 <= index < len(history):
            try:
                history[index].extra = self._current_extra()
            except Exception:
                pass

    def _depth_visual_image(self):
        """把景深图转成可显示的灰度图（长边与预览图一致）。"""
        depth = self._preview_depth_map()
        if depth is None:
            return None
        if getattr(self, "_depth_visual", None) is None:
            from PIL import Image as PILImage

            arr = np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0)
            img = PILImage.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "L").convert("RGB")
            original = getattr(self, "_original", None)
            if original is not None and img.size != original.size:
                img = img.resize(original.size, PILImage.BILINEAR)
            self._depth_visual = img
        return self._depth_visual

    # ----- 焦点标记与交互 -----

    def _update_focus_marker(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is None or not hasattr(canvas, "set_focus_point"):
            return
        point = getattr(self, "_lens_blur_focus_point", None)
        original = getattr(self, "_original", None)
        if point is None or original is None:
            canvas.set_focus_point(None)
            return
        width, height = original.size
        canvas.set_focus_point(point[0] * width, point[1] * height)

    def _leave_focus_pick(self):
        button = getattr(self, "_focus_pick_button", None)
        if button is not None and button.isChecked():
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        canvas = getattr(self, "_canvas", None)
        if canvas is not None and canvas.tool() == PhotoCanvas.TOOL_FOCUS:
            canvas.set_tool(PhotoCanvas.TOOL_ZOOM)

    def _on_focus_pick_toggled(self, checked):
        if checked:
            if getattr(self, "_original", None) is None:
                button = self._focus_pick_button
                button.blockSignals(True)
                button.setChecked(False)
                button.blockSignals(False)
                self.statusBar().showMessage("请先打开一张照片")
                return
            canvas = getattr(self, "_canvas", None)
            if canvas is not None:
                canvas.set_tool(PhotoCanvas.TOOL_FOCUS)
            if self._preview_depth_map() is None:
                self._request_depth_async()
            self.statusBar().showMessage(
                "在画面上单击要对焦的位置（再次点击按钮退出）"
            )
        else:
            canvas = getattr(self, "_canvas", None)
            if canvas is not None and canvas.tool() == PhotoCanvas.TOOL_FOCUS:
                canvas.set_tool(PhotoCanvas.TOOL_ZOOM)

    def _on_focus_picked(self, x, y):
        """画布上点了焦点位置（当前显示图的图片像素坐标）。"""
        original = getattr(self, "_original", None)
        if original is None:
            return
        width, height = original.size
        point = [
            round(min(1.0, max(0.0, float(x) / max(1, width))), 4),
            round(min(1.0, max(0.0, float(y) / max(1, height))), 4),
        ]
        old_spec = self._lens_blur_last_spec
        self._lens_blur_focus_point = point
        self._update_focus_marker()
        sliders = self._lens_blur_sliders
        if sliders["amount"].value() <= 0:
            # 还没开模糊时直接点焦点：自动打开模糊量，立刻能看到效果
            sliders["amount"].blockSignals(True)
            sliders["amount"].setValue(DEFAULT_LENS_BLUR["amount"])
            sliders["amount"].blockSignals(False)
            self._lens_blur_labels["amount"].setText(
                self._lens_blur_value_text("amount", sliders["amount"].value())
            )
        depth = self._preview_depth_map()
        if depth is not None:
            self._pending_focus_point = None
            self._set_focus_from_depth(point, depth)
        else:
            self._pending_focus_point = list(point)
            self._request_depth_async()
        self._render()
        self._update_lens_blur_status()
        self._snapshot_lens_blur(old_spec, "镜头模糊：设置焦点")
        if depth is not None:
            self.statusBar().showMessage("已按点击位置设置焦点（可继续点在别处，或再次点按钮退出）")
        else:
            self.statusBar().showMessage("已选好焦点位置，正在估算景深…")

    def _snapshot_lens_blur(self, old_spec, default_label):
        new = self._current_extra()
        old = dict(new)
        old["lens_blur"] = old_spec
        self._lens_blur_last_spec = new["lens_blur"]
        label = self._describe_extra_change(old, new)
        if label:
            self._snapshot(label)
        elif default_label:
            self._snapshot(default_label)

    def _on_lens_blur_pressed(self):
        self._lens_blur_drag_start_spec = self._lens_blur_last_spec
        self._interacting = True

    def _on_lens_blur_slider_changed(self, key):
        slider = self._lens_blur_sliders[key]
        value = slider.value()
        self._lens_blur_labels[key].setText(self._lens_blur_value_text(key, value))
        if getattr(self, "_original", None) is None:
            return
        self._update_lens_blur_status()
        if self._interacting:
            self._request_render()
            return
        old_spec = self._lens_blur_last_spec
        self._render()
        self._snapshot_lens_blur(old_spec, "")

    def _on_lens_blur_released(self):
        self._interacting = False
        self._render_timer.stop()
        if getattr(self, "_original", None) is None:
            return
        old_spec = self._lens_blur_drag_start_spec
        self._lens_blur_drag_start_spec = None
        self._render()
        self._update_lens_blur_status()
        self._snapshot_lens_blur(old_spec, "")

    def _on_blur_shape_changed(self, index):
        if getattr(self, "_original", None) is None:
            return
        old_spec = self._lens_blur_last_spec
        self._render()
        self._snapshot_lens_blur(old_spec, "")

    def _on_blur_viz_toggled(self, checked):
        self._lens_blur_show_depth = bool(checked)
        if getattr(self, "_original", None) is None:
            return
        if checked and self._preview_depth_map() is None:
            self._request_depth_async()
        self._render()
        if checked:
            self.statusBar().showMessage("正在查看深度图：亮=近，暗=远（只影响预览，不影响导出）")

    def _on_clear_lens_blur(self):
        old = self._current_extra()
        if old.get("lens_blur") is None and self._lens_blur_focus_point is None:
            return
        self._leave_focus_pick()
        self._restore_lens_blur_controls(None)
        if getattr(self, "_original", None) is not None:
            self._render()
        self._snapshot_lens_blur(old.get("lens_blur"), "镜头模糊")
        self.statusBar().showMessage("已关闭镜头模糊")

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

        # Upright 透视校正（类似 Lightroom Upright）：自动/水平/垂直/完全/引导
        upright_group = QGroupBox("Upright 透视校正")
        self._upright_group = upright_group
        u_layout = QVBoxLayout(upright_group)
        self._upright_mode_label = QLabel("当前模式：关闭")
        self._upright_mode_label.setStyleSheet("color: #aaa;")
        u_layout.addWidget(self._upright_mode_label)
        mode_grid = QGridLayout()
        mode_grid.setHorizontalSpacing(6)
        mode_grid.setVerticalSpacing(6)
        self._upright_mode_buttons = {}
        self._upright_mode_group = QButtonGroup(self)
        self._upright_mode_group.setExclusive(True)
        for idx, (key, label, tip) in enumerate((
            ("off", "关闭", "关闭透视校正"),
            ("auto", "自动", "自动检测画面里的水平/竖直线并校正"),
            ("level", "水平", "只校平倾斜（旋转）"),
            ("vertical", "垂直", "只校正汇聚的竖直线（仰拍/俯拍的梯形）"),
            ("full", "完全", "同时校正竖直线与水平线的透视"),
            ("guided", "引导", "在画面上沿本应水平或竖直的线条拖动画线（最多 4 条）"),
        )):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, k=key: self._on_upright_mode(k))
            self._upright_mode_group.addButton(button)
            mode_grid.addWidget(button, idx // 3, idx % 3)
            self._upright_mode_buttons[key] = button
        self._upright_mode_buttons["off"].setChecked(True)
        u_layout.addLayout(mode_grid)
        self._upright_hint = QLabel(UPRIGHT_MODE_HINT)
        self._upright_hint.setWordWrap(True)
        self._upright_hint.setStyleSheet("color: #888;")
        u_layout.addWidget(self._upright_hint)
        self._upright_sliders = {}
        self._upright_labels = {}
        for name, key, low, high, default in (
            ("垂直透视", "vertical", -100, 100, 0),
            ("水平透视", "horizontal", -100, 100, 0),
            ("旋转", "rotate", -250, 250, 0),
            ("缩放", "zoom", MIN_ZOOM, MAX_ZOOM, 100),
        ):
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            label = QLabel(self._upright_slider_text(key, default))
            slider.valueChanged.connect(lambda value, k=key: self._on_upright_slider_changed(k))
            slider.sliderPressed.connect(self._on_upright_slider_pressed)
            slider.sliderReleased.connect(self._on_upright_slider_released)
            self._upright_sliders[key] = slider
            self._upright_labels[key] = label
            u_layout.addLayout(self._slider_row(name, slider, label))
        self._clear_guides_button = QPushButton("清除引导线")
        self._clear_guides_button.clicked.connect(self._on_clear_guides)
        self._clear_guides_button.setEnabled(False)
        u_layout.addWidget(self._clear_guides_button)
        crop_layout.addWidget(upright_group)

    # ---------- Upright 透视校正 ----------

    @staticmethod
    def _upright_slider_text(key, value):
        if key in ("vertical", "horizontal"):
            return "0" if value == 0 else f"{value:+d}"
        if key == "rotate":
            return "0.0°" if value == 0 else f"{value / 10.0:+.1f}°"
        return f"{value}%"

    def _current_upright(self):
        """从当前滑杆 + 引导线读出 upright 参数（归一化，全默认返回 None）。"""
        sliders = getattr(self, "_upright_sliders", None)
        if not sliders:
            return None
        return normalize_upright({
            "rotate": sliders["rotate"].value() / 10.0,
            "vertical": sliders["vertical"].value() / 100.0 * KV_SLIDER_SPAN,
            "horizontal": sliders["horizontal"].value() / 100.0 * KV_SLIDER_SPAN,
            "zoom": sliders["zoom"].value(),
            "guides": [list(g) for g in getattr(self, "_upright_guides", [])],
        })

    def _check_upright_button(self, key):
        for btn_key, button in self._upright_mode_buttons.items():
            button.blockSignals(True)
            button.setChecked(btn_key == key)
            button.blockSignals(False)
        self._upright_mode = key

    def _update_upright_mode_label(self):
        label = getattr(self, "_upright_mode_label", None)
        if label is None:
            return
        mode_name = UPRIGHT_MODE_LABELS.get(self._upright_mode or "off", "关闭")
        text = f"当前模式：{mode_name}"
        guides = getattr(self, "_upright_guides", [])
        if guides:
            text += f"（引导线 {len(guides)}/{MAX_GUIDES}）"
        label.setText(text)

    def _restore_upright_controls(self, upright, keep_mode=None):
        """把 upright 参数写回滑杆与引导线（不触发信号/渲染）。"""
        sliders = getattr(self, "_upright_sliders", None)
        if not sliders:
            return
        p = upright or {}
        values = {
            "vertical": int(round(p.get("vertical", 0.0) / KV_SLIDER_SPAN * 100)),
            "horizontal": int(round(p.get("horizontal", 0.0) / KV_SLIDER_SPAN * 100)),
            "rotate": int(round(p.get("rotate", 0.0) * 10)),
            "zoom": int(p.get("zoom", 100)),
        }
        for key, slider in sliders.items():
            slider.blockSignals(True)
            slider.setValue(values[key])
            slider.blockSignals(False)
            self._upright_labels[key].setText(self._upright_slider_text(key, values[key]))
        self._upright_guides = [list(g) for g in (p.get("guides") or [])]
        if keep_mode is None:
            self._check_upright_button("off" if upright is None else "manual")
        else:
            self._check_upright_button(keep_mode)
        self._upright_hint.setText(UPRIGHT_MODE_HINT)
        self._clear_guides_button.setEnabled(bool(self._upright_guides))
        self._update_upright_mode_label()
        self._update_upright_overlay()

    def _reset_upright_state(self):
        """底图几何变化（旋转/翻转/裁剪）后重置透视校正，避免引导线坐标失效。"""
        if getattr(self, "_upright_sliders", None) is None:
            return
        self._restore_upright_controls(None, keep_mode="off")
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.set_guides([])

    def _update_upright_overlay(self):
        """把原图坐标里的引导线经当前变换映射到显示图坐标，交给画布叠加绘制。"""
        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return
        guides = getattr(self, "_upright_guides", None) or []
        original = getattr(self, "_original", None)
        if not guides or original is None:
            canvas.set_guides([])
            return
        width, height = original.size
        cur = self._current_upright()
        lines = []
        for x0, y0, x1, y1 in guides:
            ax, ay = source_to_output_point(cur, x0, y0, width, height)
            bx, by = source_to_output_point(cur, x1, y1, width, height)
            lines.append((ax * width, ay * height, bx * width, by * height))
        canvas.set_guides(lines)

    def _leave_guide_tool(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is not None and canvas.tool() == PhotoCanvas.TOOL_GUIDE:
            canvas.set_tool(PhotoCanvas.TOOL_ZOOM)

    def _on_upright_mode(self, mode):
        """点击 Upright 模式按钮：关闭 / 自动 / 水平 / 垂直 / 完全 / 引导。"""
        if mode == "off":
            self._leave_guide_tool()
            had = self._current_upright() is not None
            self._restore_upright_controls(None, keep_mode="off")
            if had and self._original is not None:
                self._render()
                self._snapshot("透视校正：关闭")
                self.statusBar().showMessage("已关闭透视校正")
            return
        if self._original is None:
            self._check_upright_button("off")
            self._update_upright_mode_label()
            self.statusBar().showMessage("请先打开一张照片，再使用 Upright 透视校正")
            return
        if mode == "guided":
            self._check_upright_button("guided")
            self._upright_hint.setText(
                "引导模式：在画面上沿本应水平或竖直的线条按住拖动画线"
                f"（1~{MAX_GUIDES} 条；画满可点「清除引导线」重来）"
            )
            self._clear_guides_button.setEnabled(True)
            self._update_upright_mode_label()
            canvas = getattr(self, "_canvas", None)
            if canvas is not None:
                canvas.set_tool(PhotoCanvas.TOOL_GUIDE)
            self._update_upright_overlay()
            self.statusBar().showMessage("引导透视校正：在画面上沿本应水平或竖直的线条拖动画一条线")
            return
        # auto / level / vertical / full：在未经透视变换的原图上自动检测直线
        self._leave_guide_tool()
        self.statusBar().showMessage(f"正在分析画面直线（Upright {UPRIGHT_MODE_LABELS.get(mode, mode)}）...")
        try:
            params = estimate_upright(self._original, mode)
        except Exception:
            params = None
        if params is None:
            current = self._current_upright()
            self._check_upright_button("off" if current is None else (self._upright_mode or "off"))
            self._update_upright_mode_label()
            self.statusBar().showMessage(
                f"Upright（{UPRIGHT_MODE_LABELS.get(mode, mode)}）：没有检测到足够的水平/竖直线，"
                "可以试试「引导」在画面上手动画线"
            )
            return
        params["guides"] = []
        self._restore_upright_controls(params, keep_mode=mode)
        self._render()
        self._snapshot(f"透视校正：{UPRIGHT_MODE_LABELS.get(mode, mode)}")
        self.statusBar().showMessage(
            f"透视校正（{UPRIGHT_MODE_LABELS.get(mode, mode)}）：旋转 {params['rotate']:+.1f}°，"
            f"垂直 {params['vertical']:+.3f}，水平 {params['horizontal']:+.3f}"
        )

    def _on_upright_slider_changed(self, key):
        slider = self._upright_sliders[key]
        value = slider.value()
        self._upright_labels[key].setText(self._upright_slider_text(key, value))
        if self._original is None:
            return
        if self._upright_mode != "guided":
            # 手动拖滑杆：模式显示为手动
            self._upright_mode = "manual"
            for button in self._upright_mode_buttons.values():
                button.blockSignals(True)
                button.setChecked(False)
                button.blockSignals(False)
            self._update_upright_mode_label()
        if self._interacting:
            self._request_render()
            return
        self._render()
        self._snapshot("透视校正：关闭" if self._current_upright() is None else "透视校正：手动调整")

    def _on_upright_slider_pressed(self):
        self._interacting = True

    def _on_upright_slider_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        self._snapshot("透视校正：关闭" if self._current_upright() is None else "透视校正：手动调整")

    def _on_clear_guides(self):
        if not self._upright_guides:
            return
        keep = "guided" if self._upright_mode == "guided" else None
        self._restore_upright_controls(None, keep_mode=keep)
        if self._original is not None:
            self._render()
            self._snapshot("透视校正：清除引导线")
        self.statusBar().showMessage("已清除引导线，可在画面上重新画线")

    def _on_upright_guide_drawn(self, x0, y0, x1, y1):
        """画布上画完一条引导线（显示图像素坐标）→ 换回原图坐标并重新求解。"""
        original = getattr(self, "_original", None)
        if original is None or self._upright_mode != "guided":
            return
        if len(self._upright_guides) >= MAX_GUIDES:
            self.statusBar().showMessage(
                f"最多 {MAX_GUIDES} 条引导线，可先点「清除引导线」再画"
            )
            return
        width, height = original.size
        cur = self._current_upright()
        sx0, sy0 = output_to_source_point(cur, x0 / width, y0 / height, width, height)
        sx1, sy1 = output_to_source_point(cur, x1 / width, y1 / height, width, height)
        clamp = lambda v: min(1.0, max(0.0, float(v)))
        guides = [list(g) for g in self._upright_guides] + [
            [clamp(sx0), clamp(sy0), clamp(sx1), clamp(sy1)]
        ]
        zoom = self._upright_sliders["zoom"].value()
        if len(guides) < 2:
            # 和 Lightroom 一样，至少两条引导线才真正开始纠正；只画一条时仅显示参考线
            params = normalize_upright({"zoom": zoom, "guides": guides})
        else:
            try:
                params = solve_from_guides(guides, (width, height), zoom=zoom)
            except Exception:
                params = None
            if params is None:
                params = normalize_upright({"zoom": zoom, "guides": guides})
        self._restore_upright_controls(params, keep_mode="guided")
        self._render()
        self._snapshot(f"透视校正：引导线（{len(guides)} 条）")
        if len(guides) == 1:
            self.statusBar().showMessage(
                "已画第 1 条引导线；再画一条竖直线或水平线即可开始校正透视（最多 4 条）"
            )
        else:
            self.statusBar().showMessage(
                f"已按 {len(guides)} 条引导线校正透视（最多 {MAX_GUIDES} 条，继续画可更精确）"
            )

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
            # 最原始图像同步旋转/翻转，保持与当前底图尺寸与方向一致
            pristine = getattr(self, "_pristine_ref", None)
            if pristine is not None and pristine[0] is not None:
                p_full, _ = apply_transform(pristine[0], degrees, flip_h)
                self._pristine_ref = (
                    p_full, make_preview(p_full), make_preview(p_full, max_edge=700),
                )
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
            self._reset_upright_state()
            self._invalidate_depth_state()
            self._reset_clone_state()  # 旋转/翻转改变画面坐标，旧取样点失效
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
