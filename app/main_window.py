"""主窗口（app 层）：界面组装与交互逻辑。"""

import os
import shutil
import sys
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, QStandardPaths, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from engine.adjust import (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
    adjust_sharpness,
    adjust_temperature,
    adjust_tones,
)
from engine.crop import PRESETS, apply_crop, crop_mask, fit_ratio_box
from engine.image_io import load_rgb, save_image
from engine.mask import apply_mask
from engine.preview import make_preview, needs_preview

from .canvas import PhotoCanvas
from .histogram_widget import HistogramWidget

ADJUSTMENTS = (
    ("亮度", "brightness", -255, 255),
    ("对比度", "contrast", -100, 100),
    ("饱和度", "saturation", -100, 100),
    ("色温", "temperature", -100, 100),
    ("锐化", "sharpness", -100, 100),
)
TONE_LABELS = ("阴影", "中间调", "高光")
ZERO_STATE = (0, 0, 0, 0, 0, 0, 0, 0)
# 局部调整与全局调整共用同一组参数/范围，称为局部亮度/局部对比度/……
ZERO_LOCAL = (0, 0, 0, 0, 0)
# 渲染链按这个顺序应用局部调整，键名与 ADJUSTMENTS 一致
ADJUST_FUNCS = {
    "brightness": adjust_brightness,
    "contrast": adjust_contrast,
    "saturation": adjust_saturation,
    "temperature": adjust_temperature,
    "sharpness": adjust_sharpness,
}

TOOLS = (
    ("关闭", PhotoCanvas.TOOL_NONE),
    ("AI 选区", PhotoCanvas.TOOL_AI),
    ("线性", PhotoCanvas.TOOL_LINEAR),
    ("径向", PhotoCanvas.TOOL_RADIAL),
    ("画笔", PhotoCanvas.TOOL_BRUSH),
)


@dataclass
class HistoryStep:
    """一步历史：全局状态 + 局部调整参数组 + 蒙版副本 + 图像引用 + 描述。

    image_ref 指向该步骤对应的 (full, preview, fast) 三图组，
    普通步骤共享同一引用，裁剪步骤指向新图组——撤销/跳转时能恢复正确图像。
    """

    state: tuple
    local: tuple  # (亮度, 对比度, 饱和度, 色温, 锐化)，与 ADJUSTMENTS 顺序一致
    mask: object  # numpy 数组副本或 None
    label: str
    image_ref: object = None  # (full, preview, fast) 元组，共享引用
    filter: object = None  # (LUT 名, 强度 0~100) 或 None
    raw: object = None  # engine.raw.RawParams 副本，RAW 参数变更时可撤销


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AuroraMate")
        self.resize(1280, 760)

        self._original = None       # 预览图（界面处理用，长边受限）
        self._original_fast = None  # 拖动时用的低清预览图（长边更小，保证流畅）
        self._original_full = None  # 原始全分辨率图（保存时用）
        self._current = None
        self._comparing = False
        self._interacting = False   # 是否正在拖动（决定用低清还是高清预览）

        # 拖动节流：把连续的 valueChanged 合并，避免每格都渲染
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(40)  # 40ms 内的多次请求合并为一次
        self._render_timer.timeout.connect(self._render)

        # RAW 参数拖动节流：250ms 内只做一次半尺寸重解码预览
        self._raw_timer = QTimer(self)
        self._raw_timer.setSingleShot(True)
        self._raw_timer.setInterval(250)
        self._raw_timer.timeout.connect(lambda: self._reprocess_raw(quick=True))
        self._raw_drag_start = None

        self._history = [HistoryStep(ZERO_STATE, ZERO_LOCAL, None, "原始状态")]
        self._history_index = 0
        self._drag_start = None  # 滑块拖拽起点（数值）
        self._local_drag_start = None  # 局部滑块拖拽起点（参数组）
        self._mask_drag_snapshot = None  # 蒙版拖拽前的副本

        # AI 选区状态：SAM 懒加载，避免每次启动都把大模型读进内存
        self._ai_segmenter = None
        self._ai_points = []        # 当前选区的点提示 [(x, y, label)]，label=1 选中 / 0 排除
        self._ai_image_id = None    # 已喂给 SAM 的预览图 id，换图/裁剪后重新 set_image
        self._ai_busy = False       # 分割进行中，防止连点

        # 滤镜状态：LUT 预设懒加载，当前选中项 + 强度
        self._luts = {}             # 显示名 -> LUT 对象
        self._filter_name = None   # 当前选中的预设名，None 表示无滤镜
        self._filter_strength = 10  # 实际强度以滑块为准，选滤镜时默认 10%
        # 用户自定义 LUT 目录（打包成 exe 后也可写），放 .cube 后点刷新即可套用
        self._user_luts_dir = self._get_user_luts_dir()

        # RAW 状态：当前打开的 RAW 路径和解码参数，供调整页 RAW 参数重新解码
        self._raw_path = None
        self._raw_params = None    # engine.raw.RawParams 实例
        self._raw_info = None      # 相机品牌与尺寸描述

        # 中间：画布 + 直方图
        self._canvas = PhotoCanvas()
        self._canvas.setText("还没打开照片\n用菜单 文件 → 打开 选一张图")
        self._canvas.maskDragStarted.connect(self._on_mask_drag_started)
        self._canvas.maskChanged.connect(self._on_mask_changed)
        self._canvas.maskDragFinished.connect(self._on_mask_drag_finished)
        self._canvas.aiClickRequested.connect(self._on_ai_click)
        self._histogram = HistogramWidget()
        self._histogram.tonesChanged.connect(self._on_tones_changed)
        self._histogram.dragStarted.connect(self._on_tone_drag_started)
        self._histogram.dragFinished.connect(self._on_tone_drag_finished)

        center = QVBoxLayout()
        center.addWidget(self._canvas, stretch=1)
        center.addWidget(self._histogram)

        # 右侧：功能分页（调整 / 蒙版 / 裁剪 / 滤镜）
        self._tabs = QTabWidget()

        # ===== 分页 1：调整 =====
        adjust_page = QWidget()
        adjust_layout = QVBoxLayout(adjust_page)

        # RAW 原始参数：只在打开 RAW 时显示，改动会重新解码底层图像
        from engine.raw import WB_LABELS, WB_MODES
        self._raw_group = QGroupBox("RAW 原始参数（改动后重新解码）")
        raw_form = QFormLayout(self._raw_group)
        self._raw_wb_combo = QComboBox()
        for mode in WB_MODES:
            self._raw_wb_combo.addItem(WB_LABELS[mode], mode)
        self._raw_wb_combo.currentIndexChanged.connect(self._on_raw_wb_changed)
        raw_form.addRow("白平衡", self._raw_wb_combo)

        self._raw_sliders = {}
        self._raw_labels = {}
        raw_specs = (
            ("exposure", "曝光补偿", -30, 30, 0),
            ("highlight_recover", "高光压缩", 0, 100, 0),
            ("tone_strength", "胶片曲线", 0, 100, 100),
        )
        for key, caption, low, high, default in raw_specs:
            slider = QSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            slider.valueChanged.connect(self._on_raw_slider_changed)
            slider.sliderPressed.connect(self._on_raw_slider_pressed)
            slider.sliderReleased.connect(self._on_raw_slider_released)
            value_label = QLabel()
            self._raw_sliders[key] = slider
            self._raw_labels[key] = value_label
            row = QHBoxLayout()
            row.addWidget(slider)
            row.addWidget(value_label)
            raw_form.addRow(caption, row)
        self._update_raw_labels()
        raw_hint = QLabel("拖动时先出低清预览，松手后按全分辨率重解码（约 1 秒）。")
        raw_hint.setWordWrap(True)
        raw_hint.setStyleSheet("color: #888;")
        raw_form.addRow(raw_hint)
        self._raw_group.setVisible(False)
        adjust_layout.addWidget(self._raw_group)

        self._sliders = {}
        self._labels = {}
        for _name, key, low, high in ADJUSTMENTS:
            self._sliders[key] = self._make_slider(low, high)
            self._labels[key] = QLabel("0")
            adjust_layout.addLayout(self._slider_row(_name, self._sliders[key], self._labels[key]))

        self._reset_button = QPushButton("重置")
        self._reset_button.setToolTip("把所有调整恢复到原始状态")
        self._reset_button.clicked.connect(self._reset)
        self._compare_button = QPushButton("按住看原图")
        self._compare_button.pressed.connect(self._show_original)
        self._compare_button.released.connect(self._show_adjusted)
        adjust_layout.addWidget(self._reset_button)
        adjust_layout.addWidget(self._compare_button)
        adjust_layout.addStretch()
        self._tabs.addTab(adjust_page, "调整")

        # ===== 分页 2：蒙版 =====
        mask_page = QWidget()
        mask_layout = QVBoxLayout(mask_page)
        self._tool_group = QButtonGroup()
        self._tool_buttons = {}
        # AI 选区单独一行，突出显示（点一下就选中物体，不用手涂）
        for name, tool in TOOLS:
            if tool != PhotoCanvas.TOOL_AI:
                continue
            ai_btn = QPushButton("AI 选区 · 点物体选中它")
            ai_btn.setToolTip("左键点击物体自动选中；Shift+左键排除某块")
            ai_btn.setCheckable(True)
            ai_btn.clicked.connect(lambda checked, t=tool: self._select_tool(t))
            self._tool_group.addButton(ai_btn)
            self._tool_buttons[tool] = ai_btn
            mask_layout.addWidget(ai_btn)

        ai_hint = QLabel(
            "单击=选中物体；按住拖动=补画/擦除（方向看下方模式，Shift 反转）；"
            "选中后拖局部滑块只调整选中的部分。"
        )
        ai_hint.setWordWrap(True)
        ai_hint.setStyleSheet("color: #888;")
        mask_layout.addWidget(ai_hint)

        # 一键选区：天空 / 人物（不用手动点，算法自动找提示点）
        quick_row = QHBoxLayout()
        self._sky_btn = QPushButton("一键选天空")
        self._sky_btn.clicked.connect(self._on_select_sky)
        self._person_btn = QPushButton("一键选人物")
        self._person_btn.clicked.connect(self._on_select_person)
        quick_row.addWidget(self._sky_btn)
        quick_row.addWidget(self._person_btn)
        mask_layout.addLayout(quick_row)

        # AI 选区与当前蒙版的合成方式
        self._ai_mode = "new"  # new / add / subtract
        self._ai_mode_group = QButtonGroup()
        mode_row = QHBoxLayout()
        for label, mode in (("新选区", "new"), ("加到蒙版", "add"), ("从蒙版减", "subtract")):
            mb = QPushButton(label)
            mb.setCheckable(True)
            mb.setChecked(mode == "new")
            mb.clicked.connect(lambda checked, m=mode: self._set_ai_mode(m))
            self._ai_mode_group.addButton(mb)
            mode_row.addWidget(mb)
        mask_layout.addLayout(mode_row)

        tool_row = QHBoxLayout()
        for name, tool in TOOLS:
            if tool == PhotoCanvas.TOOL_AI:
                continue
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(tool == PhotoCanvas.TOOL_NONE)
            btn.clicked.connect(lambda checked, t=tool: self._select_tool(t))
            self._tool_group.addButton(btn)
            self._tool_buttons[tool] = btn
            tool_row.addWidget(btn)
        mask_layout.addLayout(tool_row)

        # 局部调整：亮度/对比度/饱和度/色温/锐化，只作用于蒙版选中的区域
        self._local_sliders = {}
        self._local_labels = {}
        for name, key, low, high in ADJUSTMENTS:
            slider = QSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(0)
            slider.valueChanged.connect(self._on_local_changed)
            slider.sliderPressed.connect(self._on_local_pressed)
            slider.sliderReleased.connect(self._on_local_released)
            label = QLabel("0")
            self._local_sliders[key] = slider
            self._local_labels[key] = label
            mask_layout.addLayout(self._slider_row(f"局部{name}", slider, label))

        self._brush_slider = QSlider(Qt.Horizontal)
        self._brush_slider.setRange(5, 150)
        self._brush_slider.setValue(40)
        self._brush_slider.valueChanged.connect(
            lambda v: self._canvas.set_brush_size(v))
        self._brush_label = QLabel("笔刷: 40")
        self._brush_slider.valueChanged.connect(
            lambda v: self._brush_label.setText(f"笔刷: {v}"))
        mask_layout.addLayout(self._slider_row("笔刷大小", self._brush_slider, self._brush_label))

        mask_row = QHBoxLayout()
        self._show_mask_button = QPushButton("显示蒙版")
        self._show_mask_button.setCheckable(True)
        self._show_mask_button.toggled.connect(self._canvas.set_show_mask)
        self._clear_mask_button = QPushButton("清除蒙版")
        self._clear_mask_button.clicked.connect(self._clear_mask)
        mask_row.addWidget(self._show_mask_button)
        mask_row.addWidget(self._clear_mask_button)
        mask_layout.addLayout(mask_row)
        mask_layout.addStretch()
        self._tabs.addTab(mask_page, "蒙版")

        # ===== 分页 3：裁剪 =====
        crop_page = QWidget()
        crop_layout = QVBoxLayout(crop_page)
        self._crop_button = QPushButton("进入裁剪")
        self._crop_button.setCheckable(True)
        self._crop_button.toggled.connect(self._toggle_crop)
        crop_layout.addWidget(self._crop_button)

        self._preset_combo = QComboBox()
        for name in PRESETS:
            self._preset_combo.addItem(name)
        self._preset_combo.currentTextChanged.connect(self._on_preset_changed)
        crop_layout.addWidget(self._preset_combo)

        custom_row = QHBoxLayout()
        self._ratio_w = QLineEdit("16")
        self._ratio_h = QLineEdit("9")
        self._ratio_w.setPlaceholderText("宽")
        self._ratio_h.setPlaceholderText("高")
        self._apply_ratio = QPushButton("自定义")
        self._apply_ratio.clicked.connect(self._on_custom_ratio)
        custom_row.addWidget(self._ratio_w)
        custom_row.addWidget(QLabel(":"))
        custom_row.addWidget(self._ratio_h)
        custom_row.addWidget(self._apply_ratio)
        crop_layout.addLayout(custom_row)

        crop_action_row = QHBoxLayout()
        self._rotate_crop_button = QPushButton("旋转比例")
        self._rotate_crop_button.clicked.connect(self._on_rotate_crop)
        self._apply_crop_button = QPushButton("应用裁剪")
        self._apply_crop_button.clicked.connect(self._on_apply_crop)
        crop_action_row.addWidget(self._rotate_crop_button)
        crop_action_row.addWidget(self._apply_crop_button)
        crop_layout.addLayout(crop_action_row)
        crop_layout.addStretch()
        self._tabs.addTab(crop_page, "裁剪")

        # ===== 分页 4：滤镜 =====
        filter_page = QWidget()
        filter_layout = QVBoxLayout(filter_page)
        filter_layout.addWidget(QLabel("胶片滤镜（点击套用，可叠加在调整之上）"))

        # 所有滤镜（含内置 5 款）都在用户目录里，可直接修改/删除/替换
        custom_row = QHBoxLayout()
        self._open_luts_folder_button = QPushButton("打开文件夹")
        self._open_luts_folder_button.clicked.connect(self._open_luts_folder)
        self._refresh_luts_button = QPushButton("刷新")
        self._refresh_luts_button.clicked.connect(self._on_refresh_luts)
        self._restore_defaults_button = QPushButton("恢复默认")
        self._restore_defaults_button.clicked.connect(self._restore_default_luts)
        custom_row.addWidget(self._open_luts_folder_button)
        custom_row.addWidget(self._refresh_luts_button)
        custom_row.addWidget(self._restore_defaults_button)
        filter_layout.addLayout(custom_row)
        self._luts_path_label = QLabel(f"滤镜文件夹（可增删 .cube）：\n{self._user_luts_dir}")
        self._luts_path_label.setWordWrap(True)
        self._luts_path_label.setStyleSheet("color: #888;")
        filter_layout.addWidget(self._luts_path_label)

        self._filter_list = QListWidget()
        self._filter_list.currentItemChanged.connect(self._on_filter_selected)
        filter_layout.addWidget(self._filter_list, stretch=1)

        self._filter_strength_slider = self._make_slider(0, 100)
        self._filter_strength_slider.setValue(0)
        self._filter_strength_slider.valueChanged.connect(self._on_filter_strength_changed)
        self._filter_strength_slider.sliderPressed.connect(self._on_filter_pressed)
        self._filter_strength_slider.sliderReleased.connect(self._on_filter_released)
        self._filter_strength_label = QLabel("强度: 0%")
        filter_layout.addLayout(
            self._slider_row("滤镜强度", self._filter_strength_slider, self._filter_strength_label)
        )

        self._clear_filter_button = QPushButton("清除滤镜")
        self._clear_filter_button.clicked.connect(self._clear_filter)
        filter_layout.addWidget(self._clear_filter_button)

        hint = QLabel("默认 5 款来自 spektrafilm（CC BY-SA 4.0），首次启动已复制到上面的文件夹；"
                      "可直接改文件内容或增删 .cube，点「刷新」生效。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        filter_layout.addWidget(hint)
        self._tabs.addTab(filter_page, "滤镜")
        self._load_filter_presets()

        # 左侧：历史步骤常驻，切换右侧分页不受影响
        left_panel = QVBoxLayout()
        left_panel.addWidget(QLabel("历史步骤"))
        self._history_list = QListWidget()
        self._history_list.currentRowChanged.connect(self._on_history_clicked)
        left_panel.addWidget(self._history_list, stretch=1)
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        left_widget.setMinimumWidth(180)
        left_widget.setMaximumWidth(260)

        # 右侧：工作区分页（调整 / 蒙版 / 裁剪 / 滤镜）
        right_panel = QVBoxLayout()
        right_panel.addWidget(self._tabs)
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        right_widget.setMinimumWidth(260)
        right_widget.setMaximumWidth(320)

        # 三栏：左历史 | 中画布+直方图 | 右工作区
        layout = QHBoxLayout()
        layout.addWidget(left_widget)
        layout.addLayout(center, stretch=1)
        layout.addWidget(right_widget)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self._create_menu()
        self._update_history_actions()
        self._refresh_history_list()
        self.statusBar().showMessage("就绪")

    def _make_slider(self, low, high):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(low, high)
        slider.setValue(0)
        slider.valueChanged.connect(self._on_adjust)
        slider.sliderPressed.connect(self._on_slider_pressed)
        slider.sliderReleased.connect(self._on_slider_released)
        return slider

    def _slider_row(self, name, slider, value_label):
        row = QVBoxLayout()
        header = QHBoxLayout()
        header.addWidget(QLabel(name))
        header.addStretch()
        header.addWidget(value_label)
        row.addLayout(header)
        row.addWidget(slider)
        return row

    def _create_menu(self):
        file_menu = self.menuBar().addMenu("文件")
        open_action = QAction("打开...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_image)
        file_menu.addAction(open_action)
        save_action = QAction("另存为...", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._save_image)
        file_menu.addAction(save_action)
        self._raw_action = QAction("RAW 参数（在调整页）", self)
        self._raw_action.setEnabled(False)
        self._raw_action.triggered.connect(self._goto_raw_adjustments)
        file_menu.addAction(self._raw_action)
        quit_action = QAction("退出", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = self.menuBar().addMenu("编辑")
        self._undo_action = QAction("撤销", self)
        self._undo_action.setShortcut(QKeySequence.Undo)
        self._undo_action.triggered.connect(self._undo)
        edit_menu.addAction(self._undo_action)
        self._redo_action = QAction("重做", self)
        self._redo_action.setShortcuts([QKeySequence.Redo, QKeySequence("Ctrl+Shift+Z")])
        self._redo_action.triggered.connect(self._redo)
        edit_menu.addAction(self._redo_action)

        help_menu = self.menuBar().addMenu("帮助")
        about_action = QAction("关于 AuroraMate", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # ---------- 全局调整 ----------

    def _current_state(self):
        sliders = tuple(self._sliders[key].value() for _n, key, _l, _h in ADJUSTMENTS)
        return sliders + self._histogram.tones()

    @staticmethod
    def _describe_change(old, new):
        names = [a[0] for a in ADJUSTMENTS] + list(TONE_LABELS)
        parts = [f"{name} {after:+d}" for name, before, after in zip(names, old, new) if before != after]
        return "，".join(parts) if parts else "调整"

    def _current_image_ref(self):
        return (self._original_full, self._original, self._original_fast)

    def _snapshot(self, label, force=False):
        """把当前完整状态（全局滑块+局部参数组+蒙版+图像引用）记为一步历史。"""
        state = self._current_state()
        local = self._current_local()
        filt = self._current_filter()
        mask = None if self._canvas.mask() is None else self._canvas.mask().copy()
        image_ref = self._current_image_ref()
        cur = self._history[self._history_index]
        same_images = cur.image_ref is not None and all(
            a is b for a, b in zip(image_ref, cur.image_ref)
        )
        raw_now = self._current_raw_params()
        cur_raw = getattr(cur, "raw", None)
        if not force and state == cur.state and local == cur.local and filt == cur.filter \
                and self._raw_equal(raw_now, cur_raw) \
                and self._masks_equal(mask, cur.mask) and same_images:
            return
        self._history = self._history[: self._history_index + 1]
        self._history.append(HistoryStep(state, local, mask, label, image_ref, filt, raw_now))
        self._history_index = len(self._history) - 1
        self._update_history_actions()
        self._refresh_history_list()

    @staticmethod
    def _masks_equal(a, b):
        if a is None or b is None:
            return a is b
        return a.shape == b.shape and bool(np.array_equal(a, b))

    def _apply_state(self, step):
        # 撤销/跳转后旧的点提示已失效，下次点击重新从单点开始
        self._ai_points = []
        # 恢复该步骤对应的图像（普通步骤共享引用，裁剪步骤指向裁剪后的图）
        if step.image_ref is not None:
            self._original_full, self._original, self._original_fast = step.image_ref
        for (_name, key, _low, _high), value in zip(ADJUSTMENTS, step.state[:5]):
            slider = self._sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._labels[key].setText(str(value))
        self._histogram.set_tones(*step.state[5:])
        self._restore_local(step.local)
        self._restore_filter(getattr(step, "filter", None))
        # RAW 参数只恢复控件数值；图像本身由 image_ref 切回对应解码版本，无需重解码
        raw = getattr(step, "raw", None)
        if raw is not None:
            self._set_raw_controls(raw)
        self._canvas.set_mask(step.mask)
        self._render()

    # ---------- 交互信号 ----------

    def _on_slider_pressed(self):
        self._drag_start = self._current_state()
        self._interacting = True

    def _on_slider_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()  # 松手用高清重绘
        current = self._current_state()
        if self._drag_start is not None and self._drag_start != current:
            self._snapshot(self._describe_change(self._drag_start, current))
        self._drag_start = None

    def _on_tone_drag_started(self):
        self._drag_start = self._current_state()
        self._interacting = True

    def _on_tones_changed(self, shadows, midtones, highlights):
        self._request_render()

    def _on_tone_drag_finished(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        current = self._current_state()
        if self._drag_start is not None and self._drag_start != current:
            self._snapshot(self._describe_change(self._drag_start, current))
        self._drag_start = None

    def _on_local_pressed(self):
        self._local_drag_start = self._current_local()
        self._interacting = True

    def _on_local_changed(self, value):
        sender = self.sender()
        for _name, key, _low, _high in ADJUSTMENTS:
            if sender is self._local_sliders[key]:
                self._local_labels[key].setText(str(value))
                break
        if self._interacting:
            self._request_render()  # 拖动中：节流 + 低清
        else:
            self._render()          # 重置/撤销时的代码设值：直接高清

    def _on_local_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()  # 松手用高清重绘
        current = self._current_local()
        if self._local_drag_start is not None and self._local_drag_start != current:
            self._snapshot(self._describe_local_change(self._local_drag_start, current))
        self._local_drag_start = None

    def _current_local(self):
        """返回当前局部调整参数组，顺序与 ADJUSTMENTS 一致。"""
        return tuple(self._local_sliders[key].value() for _n, key, _l, _h in ADJUSTMENTS)

    @staticmethod
    def _describe_local_change(old, new):
        names = [f"局部{a[0]}" for a in ADJUSTMENTS]
        parts = [f"{name} {after:+d}" for name, before, after in zip(names, old, new) if before != after]
        return "，".join(parts) if parts else "局部调整"

    def _restore_local(self, values):
        """把一组局部参数恢复到滑块（兼容旧历史里单个整数的写法）。"""
        if not isinstance(values, (tuple, list)):
            values = (values,) + (0,) * (len(ADJUSTMENTS) - 1)
        for (_name, key, _low, _high), value in zip(ADJUSTMENTS, values):
            slider = self._local_sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._local_labels[key].setText(str(value))

    def _on_mask_drag_started(self):
        self._interacting = True
        m = self._canvas.mask()
        self._mask_drag_snapshot = None if m is None else m.copy()

    def _on_mask_changed(self):
        self._request_render()

    def _on_mask_drag_finished(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        tool = self._current_tool_name()
        snapshot = self._mask_drag_snapshot
        cur_mask = self._canvas.mask()
        if not self._masks_equal(snapshot, cur_mask):
            self._snapshot(f"蒙版：{tool}")
        self._mask_drag_snapshot = None

    def _current_tool_name(self):
        for name, tool in TOOLS:
            if tool == PhotoCanvas.TOOL_NONE:
                continue
            if self._tool_buttons[tool].isChecked():
                return name
        return "画笔"

    def _select_tool(self, tool):
        self._canvas.set_tool(tool)
        for t, btn in self._tool_buttons.items():
            btn.setChecked(t == tool)
        # 选中任何蒙版工具时自动打开蒙版预览，方便看到涂在哪里
        if tool != PhotoCanvas.TOOL_NONE and not self._show_mask_button.isChecked():
            self._show_mask_button.setChecked(True)

    def _clear_mask(self):
        self._canvas.set_mask(None)
        self._ai_points = []
        self._snapshot("清除蒙版")
        self._render()

    # ---------- AI 选区 ----------

    def _set_ai_mode(self, mode):
        """切换 AI 选区与当前蒙版的合成方式，同时切换画布的拖动方向。"""
        self._ai_mode = mode
        # 从蒙版减模式下，拖动默认擦除（等同橡皮）；其余模式拖动默认补画
        self._canvas.set_ai_drag_erase(mode == "subtract")
        # 切换模式后，上一次的点提示不再适用，下次点击重新开始
        self._ai_points = []
        hints = {
            "new": "新选区：点击替换蒙版；拖动补画，Shift+拖动擦除",
            "add": "加到蒙版：逐个点击并入物体；拖动补画，Shift+拖动擦除",
            "subtract": "从蒙版减：点击挖掉选中区域；拖动即擦除（橡皮），Shift+拖动补画",
        }
        self.statusBar().showMessage(hints[mode])

    @staticmethod
    def _combine_ai_mask(current, selected, mode):
        """按模式把 AI 选区与当前蒙版合成，返回新蒙版。"""
        if mode == "new" or current is None:
            return selected
        if mode == "add":
            return np.maximum(current, selected)
        # 从当前蒙版减去：current * (1 - selected)
        return current * (1.0 - selected)

    def _get_segmenter(self):
        """懒加载 SAM：第一次用 AI 选区才加载模型，避免拖慢启动。

        用 importlib 动态导入，这样打包主程序时不会把 torch/SAM 一起塞进 exe。
        """
        if self._ai_segmenter is not None:
            return self._ai_segmenter
        self.statusBar().showMessage("正在加载 AI 模型（首次约几秒）...")
        QApplication.processEvents()
        try:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)
            import importlib
            module = importlib.import_module("ai.sam_engine")
            self._ai_segmenter = module.Segmenter(model_type="vit_b")
        except ImportError as e:
            raise RuntimeError(
                "AI 选区缺少依赖。请在项目目录执行：\n"
                "uv pip install --python .venv/Scripts/python.exe -r ai/requirements.txt\n"
                f"原始错误：{e}"
            )
        except FileNotFoundError as e:
            raise RuntimeError(f"找不到 SAM 模型权重：\n{e}")
        return self._ai_segmenter

    def _on_ai_click(self, x, y, positive):
        """画布点击 → SAM 分割 → 写入蒙版 → 记一步历史。"""
        if self._original is None or self._ai_busy:
            return
        self._ai_busy = True
        try:
            segmenter = self._get_segmenter()
            self.statusBar().showMessage("AI 正在识别选区...")
            QApplication.processEvents()
            # SAM 的图片嵌入按预览图缓存；换图/裁剪后 id 变化才重新 set_image
            if self._ai_image_id != id(self._original):
                segmenter.set_image(np.array(self._original))
                self._ai_image_id = id(self._original)
                self._ai_points = []

            points_before = list(self._ai_points)
            self._ai_points.append((x, y, 1 if positive else 0))
            try:
                if len(self._ai_points) == 1:
                    mask, score = segmenter.click(x, y, positive=positive)
                else:
                    mask, score = segmenter.click_multi(self._ai_points)
            except Exception:
                # 分割失败时回滚这个点，下次点击从干净状态开始
                self._ai_points = points_before
                raise
            # 加/减模式下每次点击都是独立物体，分割后清空点集，避免下次误累积
            if self._ai_mode in ("add", "subtract"):
                self._ai_points = []

            # SAM 用的是预览图，返回的蒙版尺寸正好和画布一致，无需缩放
            combined = self._combine_ai_mask(self._canvas.mask(), mask, self._ai_mode)
            self._canvas.set_mask(combined)
            self._render()
            mode_name = {"new": "新选区", "add": "加到蒙版", "subtract": "从蒙版减"}[self._ai_mode]
            self._snapshot(
                f"AI {mode_name} · {len(self._ai_points)} 点 · 得分 {score:.2f}"
            )
            self.statusBar().showMessage(
                f"AI {mode_name}完成（得分 {score:.2f}）。可直接拖动微调，Shift+拖动擦除。"
            )
        except Exception as e:
            QMessageBox.warning(self, "AI 选区失败", str(e))
            self.statusBar().showMessage(f"AI 选区失败：{e}")
        finally:
            self._ai_busy = False

    def _prepare_ai_image(self):
        """确保 segmenter 已加载且已 set_image，返回 segmenter。"""
        segmenter = self._get_segmenter()
        if self._ai_image_id != id(self._original):
            segmenter.set_image(np.array(self._original))
            self._ai_image_id = id(self._original)
            self._ai_points = []
        return segmenter

    def _apply_ai_result(self, mask, score, label):
        """把 AI 蒙版按当前模式合成、写画布、渲染、记历史。"""
        combined = self._combine_ai_mask(self._canvas.mask(), mask, self._ai_mode)
        self._canvas.set_mask(combined)
        self._render()
        self._snapshot(label)
        self.statusBar().showMessage(f"{label}（得分 {score:.2f}）。可拖动微调，Shift+拖动擦除。")

    def _on_select_sky(self):
        """一键选中天空：颜色启发式找种子点 → SAM 精确分割。"""
        if self._original is None or self._ai_busy:
            return
        self._ai_busy = True
        try:
            segmenter = self._prepare_ai_image()
            self.statusBar().showMessage("AI 正在识别天空...")
            QApplication.processEvents()
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)
            import importlib
            smart = importlib.import_module("ai.smart_mask")
            mask, score, note = smart.select_sky(segmenter, np.array(self._original))
            mode_name = {"new": "新选区", "add": "加到蒙版", "subtract": "从蒙版减"}[self._ai_mode]
            self._apply_ai_result(mask, score, f"AI 选天空 · {mode_name}")
            if note:
                self.statusBar().showMessage(f"选天空完成：{note}。按模式已合成蒙版，可拖动微调。")
        except Exception as e:
            QMessageBox.warning(self, "一键选天空失败", str(e))
            self.statusBar().showMessage(f"一键选天空失败：{e}")
        finally:
            self._ai_busy = False

    def _on_select_person(self):
        """一键选中人物：YOLO 检测框 → SAM 精修轮廓。"""
        if self._original is None or self._ai_busy:
            return
        self._ai_busy = True
        try:
            segmenter = self._prepare_ai_image()
            self.statusBar().showMessage("AI 正在检测人物（首次会下载约 6MB 模型）...")
            QApplication.processEvents()
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if root not in sys.path:
                sys.path.insert(0, root)
            import importlib
            smart = importlib.import_module("ai.smart_mask")
            mask, score, note = smart.select_person(segmenter, np.array(self._original))
            if mask is None:
                self.statusBar().showMessage(note)
                QMessageBox.information(self, "一键选人物", note)
                return
            mode_name = {"new": "新选区", "add": "加到蒙版", "subtract": "从蒙版减"}[self._ai_mode]
            self._apply_ai_result(mask, score, f"AI 选人物 · {mode_name}")
            self.statusBar().showMessage(f"{note}，已合成蒙版（得分 {score:.2f}）。可拖动微调。")
        except Exception as e:
            QMessageBox.warning(self, "一键选人物失败", str(e))
            self.statusBar().showMessage(f"一键选人物失败：{e}")
        finally:
            self._ai_busy = False

    # ---------- 滤镜 ----------

    def _get_user_luts_dir(self):
        """用户自定义 LUT 目录：文档/AuroraMate/LUTs，打包成 exe 后仍可写。"""
        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        if not docs:
            docs = os.path.expanduser("~")
        return os.path.normpath(os.path.join(docs, "AuroraMate", "LUTs"))

    def _builtin_luts_dir(self):
        """程序自带的 5 款 LUT 只读源目录（打包后在 _MEIPASS 里）。"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "resources", "luts")

    def _seed_builtin_luts(self):
        """首次运行把内置 5 款复制到用户目录，之后一切都以用户目录为准。"""
        marker = os.path.join(self._user_luts_dir, ".auroramate_seeded")
        if os.path.exists(marker):
            return
        src = self._builtin_luts_dir()
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
            for name in sorted(os.listdir(src)):
                if not name.lower().endswith(".cube"):
                    continue
                dst = os.path.join(self._user_luts_dir, name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(src, name), dst)
            with open(marker, "w", encoding="utf-8") as fh:
                fh.write("AuroraMate 已复制默认滤镜到本文件夹，可自由修改或删除。\n")
        except Exception as e:
            self.statusBar().showMessage(f"初始化滤镜文件夹失败：{e}")

    def _restore_default_luts(self):
        """把被删掉的内置滤镜复制回来，已存在的同名文件不覆盖。"""
        src = self._builtin_luts_dir()
        restored = 0
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
            for name in sorted(os.listdir(src)):
                if not name.lower().endswith(".cube"):
                    continue
                dst = os.path.join(self._user_luts_dir, name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(src, name), dst)
                    restored += 1
        except Exception as e:
            QMessageBox.warning(self, "恢复默认滤镜失败", str(e))
            return
        self._load_filter_presets()
        QMessageBox.information(
            self, "恢复默认滤镜",
            f"已恢复 {restored} 个默认滤镜。\n已存在的同名文件保持原样，未被覆盖。"
        )

    def _open_luts_folder(self):
        """打开（必要时先创建）用户 LUT 文件夹。"""
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
        except Exception as e:
            QMessageBox.warning(self, "无法创建 LUT 文件夹", f"{self._user_luts_dir}\n\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(self._user_luts_dir))
        self.statusBar().showMessage(f"LUT 文件夹：{self._user_luts_dir}")

    def _on_refresh_luts(self):
        """重新扫描用户 LUT 目录，不用重启即可套用改动。"""
        previous = self._filter_name
        self._load_filter_presets()
        count = len(self._luts)
        if previous and previous not in self._luts:
            QMessageBox.information(
                self, "滤镜列表已刷新",
                f"已加载 {count} 个滤镜预设。\n\n之前使用的「{previous}」文件已不在，滤镜已取消。",
            )
        else:
            self.statusBar().showMessage(f"滤镜列表已刷新：共 {count} 个预设")
        self._render()

    def _load_filter_presets(self):
        """只扫描用户 LUT 目录；内置 5 款首次启动时已复制进去。"""
        user_dir = self._user_luts_dir
        try:
            os.makedirs(user_dir, exist_ok=True)
        except Exception:
            pass
        self._seed_builtin_luts()

        keep = self._filter_name
        try:
            from engine.lut import load_luts
            presets = load_luts(user_dir)
        except Exception as e:
            presets = []
            self.statusBar().showMessage(f"滤镜预设加载失败：{e}")

        self._luts = {name: lut for name, lut in presets}

        self._filter_list.blockSignals(True)
        self._filter_list.clear()
        for name in self._luts:
            self._filter_list.addItem(name)
        if not self._luts:
            self._filter_list.addItem("（滤镜文件夹里没有 .cube，点「恢复默认」或「打开文件夹」）")
            self._filter_list.setEnabled(False)
        else:
            self._filter_list.setEnabled(True)

        if keep in self._luts:
            items = self._filter_list.findItems(keep, Qt.MatchExactly)
            if items:
                self._filter_list.setCurrentItem(items[0])
            self._filter_name = keep  # 刷新不改变当前已套用的滤镜
        else:
            self._filter_list.setCurrentRow(-1)
            self._filter_name = None
            self._filter_strength_slider.blockSignals(True)
            self._filter_strength_slider.setValue(0)
            self._filter_strength_slider.blockSignals(False)
            self._filter_strength_label.setText("强度: 0%")
        self._filter_list.blockSignals(False)

    def _get_lut(self, name):
        if not name:
            return None
        return self._luts.get(name)

    def _current_filter(self):
        if self._filter_name is None:
            return None
        return (self._filter_name, self._filter_strength_slider.value())

    def _on_filter_selected(self, current, previous):
        if current is None or not self._luts:
            return
        name = current.text()
        if name not in self._luts:
            return
        self._filter_name = name
        self._filter_strength_slider.blockSignals(True)
        self._filter_strength_slider.setValue(10)
        self._filter_strength_slider.blockSignals(False)
        self._filter_strength_label.setText("强度: 10%")
        self._render()
        self._snapshot(f"滤镜：{name}")

    def _on_filter_pressed(self):
        self._filter_pressed_value = self._filter_strength_slider.value()
        self._interacting = True

    def _on_filter_strength_changed(self, value):
        self._filter_strength_label.setText(f"强度: {value}%")
        if self._interacting:
            self._request_render()
        else:
            self._render()

    def _on_filter_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        value = self._filter_strength_slider.value()
        if getattr(self, "_filter_pressed_value", value) != value and self._filter_name:
            self._snapshot(f"滤镜强度：{self._filter_name} {value}%")

    def _clear_filter(self):
        if self._filter_name is None:
            return
        self._filter_list.blockSignals(True)
        self._filter_list.setCurrentRow(-1)
        self._filter_list.blockSignals(False)
        self._filter_name = None
        self._filter_strength_slider.blockSignals(True)
        self._filter_strength_slider.setValue(0)
        self._filter_strength_slider.blockSignals(False)
        self._filter_strength_label.setText("强度: 0%")
        self._render()
        self._snapshot("清除滤镜")

    def _restore_filter(self, value):
        """从历史恢复滤镜状态（value 是 (名字, 强度) 或 None）。"""
        self._filter_list.blockSignals(True)
        self._filter_strength_slider.blockSignals(True)
        if value is None:
            self._filter_name = None
            self._filter_list.setCurrentRow(-1)
            self._filter_strength_slider.setValue(0)
            self._filter_strength_label.setText("强度: 0%")
        else:
            name, strength = value
            self._filter_name = name if name in self._luts else None
            items = self._filter_list.findItems(name, Qt.MatchExactly) if self._filter_name else []
            if items:
                self._filter_list.setCurrentItem(items[0])
            else:
                self._filter_list.setCurrentRow(-1)
            self._filter_strength_slider.setValue(int(strength))
            self._filter_strength_label.setText(f"强度: {int(strength)}%")
        self._filter_list.blockSignals(False)
        self._filter_strength_slider.blockSignals(False)

    # ---------- 历史跳转 ----------

    def _undo(self):
        if self._history_index <= 0:
            return
        self._history_index -= 1
        self._apply_state(self._history[self._history_index])
        self._after_jump(f"撤销 → 第 {self._history_index + 1}/{len(self._history)} 步")

    def _redo(self):
        if self._history_index >= len(self._history) - 1:
            return
        self._history_index += 1
        self._apply_state(self._history[self._history_index])
        self._after_jump(f"重做 → 第 {self._history_index + 1}/{len(self._history)} 步")

    def _on_history_clicked(self, row):
        if row < 0 or row == self._history_index:
            return
        self._history_index = row
        self._apply_state(self._history[row])
        self._after_jump(f"跳到第 {row + 1} 步：{self._history[row].label}")

    def _after_jump(self, message):
        self._update_history_actions()
        self._refresh_history_list()
        self.statusBar().showMessage(message)

    def _update_history_actions(self):
        self._undo_action.setEnabled(self._history_index > 0)
        self._redo_action.setEnabled(self._history_index < len(self._history) - 1)

    def _refresh_history_list(self):
        self._history_list.blockSignals(True)
        self._history_list.clear()
        for i, step in enumerate(self._history):
            marker = "▶ " if i == self._history_index else "   "
            self._history_list.addItem(f"{marker}{i + 1}. {step.label}")
        self._history_list.setCurrentRow(self._history_index)
        self._history_list.blockSignals(False)

    # ---------- 裁剪 ----------

    def _current_ratio(self):
        name = self._preset_combo.currentText()
        return PRESETS.get(name, (0, 0))

    def _toggle_crop(self, checked):
        if checked:
            if self._original is None:
                QMessageBox.information(self, "提示", "请先打开一张照片。")
                self._crop_button.setChecked(False)
                return
            ratio = self._current_ratio()
            if ratio == (0, 0):
                box = (0, 0, self._original.width, self._original.height)
            else:
                box = fit_ratio_box(self._original.size, *ratio)
            # 默认留 12% 边距，四周都有空间可移动/拉伸，避免一进来框就顶死边界
            px = int(box[2] * 0.12)
            py = int(box[3] * 0.12)
            box = (
                box[0] + px, box[1] + py,
                max(20, box[2] - 2 * px), max(20, box[3] - 2 * py),
            )
            self._canvas.start_crop(box, ratio)
            self.statusBar().showMessage("裁剪模式：拖动框或四角调整，选好比例后点“应用裁剪”")
        else:
            self._canvas.stop_crop()

    def _on_preset_changed(self, name):
        if self._crop_button.isChecked():
            self._canvas.set_crop_ratio(PRESETS.get(name, (0, 0)))

    def _on_custom_ratio(self):
        try:
            rw = int(self._ratio_w.text())
            rh = int(self._ratio_h.text())
            if rw <= 0 or rh <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "比例无效", "请输入两个正整数，例如 16 和 9。")
            return
        self._preset_combo.setCurrentIndex(-1)  # 取消预设选中
        if self._crop_button.isChecked():
            self._canvas.set_crop_ratio((rw, rh))
        self.statusBar().showMessage(f"自定义比例 {rw}:{rh}")

    def _on_rotate_crop(self):
        if not self._crop_button.isChecked():
            QMessageBox.information(self, "提示", "请先点“进入裁剪”。")
            return
        self._canvas.rotate_crop_ratio()
        # 同步预设下拉（若旋转后正好等于某个预设）
        box = self._canvas.crop_box()
        if box and box[2] > 0 and box[3] > 0:
            for name, (rw, rh) in PRESETS.items():
                if rw and rh and abs(box[2] / box[3] - rw / rh) < 0.02:
                    self._preset_combo.blockSignals(True)
                    self._preset_combo.setCurrentText(name)
                    self._preset_combo.blockSignals(False)
                    break

    def _on_apply_crop(self):
        if not self._crop_button.isChecked() or self._canvas.crop_box() is None:
            QMessageBox.information(self, "提示", "请先点“进入裁剪”并调整好框。")
            return
        box = self._canvas.crop_box()
        try:
            # 在预览图上裁剪，得到新的三图组
            new_preview = apply_crop(self._original, box)
            new_fast = make_preview(new_preview, max_edge=700)
            # 全分辨率图按相同比例裁剪
            fw, fh = self._original_full.size
            pw, ph = self._original.size
            full_box = (
                int(box[0] * fw / pw), int(box[1] * fh / ph),
                int(box[2] * fw / pw), int(box[3] * fh / ph),
            )
            new_full = apply_crop(self._original_full, full_box)
            # 蒙版同步裁剪
            new_mask = crop_mask(self._canvas.mask(), box)

            self._original_full = new_full
            self._original = new_preview
            self._original_fast = new_fast
            self._canvas.set_mask(new_mask)
            self._ai_points = []  # 裁剪后旧点坐标失效
        except Exception as e:
            QMessageBox.warning(self, "裁剪失败", f"无法完成裁剪：\n{e}")
            return

        # 退出裁剪模式，记一步历史（含新图像引用）
        self._crop_button.setChecked(False)
        self._canvas.stop_crop()
        self._snapshot(f"裁剪 → {new_full.width}×{new_full.height}", force=True)
        self._render()
        self.statusBar().showMessage(
            f"已裁剪：{new_full.width} × {new_full.height} 像素（可 Ctrl+Z 撤销）"
        )

    # ---------- RAW 处理 ----------

    def _open_raw(self, path):
        """打开 RAW：按默认参数解码，参数随后在「调整」页里实时改。"""
        try:
            from engine import raw as rawmod
        except ImportError as e:
            QMessageBox.warning(self, "无法读取 RAW", f"缺少 rawpy 依赖：\n{e}")
            return False
        try:
            info = rawmod.probe(path)
        except Exception as e:
            QMessageBox.warning(self, "无法读取 RAW", f"这张 RAW 无法解码：\n{e}")
            return False

        params = rawmod.RawParams()  # 默认参数，打开后再用调整页细调
        if not self._decode_raw(path, params):
            return False
        self._raw_path = path
        self._raw_params = params
        self._raw_info = str(info)
        self._raw_action.setEnabled(True)
        return True

    def _update_raw_labels(self):
        """把 RAW 滑块的整数值显示成带单位的文本。"""
        self._raw_labels["exposure"].setText(
            f"{self._raw_sliders['exposure'].value() / 10:+.1f} EV")
        self._raw_labels["highlight_recover"].setText(
            f"{self._raw_sliders['highlight_recover'].value()}%")
        self._raw_labels["tone_strength"].setText(
            f"{self._raw_sliders['tone_strength'].value()}%")

    def _set_raw_controls(self, params):
        """把一组 RawParams 写回调整页控件（不触发重解码）。"""
        from engine.raw import RawParams, WB_MODES
        p = params or RawParams()
        idx = WB_MODES.index(p.white_balance) if p.white_balance in WB_MODES else 0
        self._raw_wb_combo.blockSignals(True)
        self._raw_wb_combo.setCurrentIndex(idx)
        self._raw_wb_combo.blockSignals(False)
        values = {
            "exposure": int(round(p.exposure * 10)),
            "highlight_recover": int(round(p.highlight_recover * 100)),
            "tone_strength": int(round(p.tone_strength * 100)),
        }
        for key, value in values.items():
            slider = self._raw_sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self._update_raw_labels()

    def _current_raw_params(self):
        """从调整页控件读出当前 RAW 参数；非 RAW 返回 None。"""
        if not self._raw_path:
            return None
        from engine.raw import RawParams
        return RawParams(
            white_balance=self._raw_wb_combo.currentData(),
            exposure=self._raw_sliders["exposure"].value() / 10.0,
            highlight_recover=self._raw_sliders["highlight_recover"].value() / 100.0,
            tone_strength=self._raw_sliders["tone_strength"].value() / 100.0,
        )

    @staticmethod
    def _raw_equal(a, b):
        if a is None or b is None:
            return a is b
        return (a.white_balance == b.white_balance and a.exposure == b.exposure
                and a.highlight_recover == b.highlight_recover
                and a.tone_strength == b.tone_strength)

    def _describe_raw_change(self, old, new):
        from engine.raw import WB_LABELS
        parts = []
        if old.white_balance != new.white_balance:
            parts.append(f"白平衡 {WB_LABELS[new.white_balance]}")
        if old.exposure != new.exposure:
            parts.append(f"曝光 {new.exposure:+.1f}EV")
        if old.highlight_recover != new.highlight_recover:
            parts.append(f"高光 {new.highlight_recover * 100:.0f}%")
        if old.tone_strength != new.tone_strength:
            parts.append(f"胶片曲线 {new.tone_strength * 100:.0f}%")
        return "RAW：" + ("，".join(parts) if parts else "参数调整")

    def _reprocess_raw(self, quick=False):
        """按调整页当前参数重新解码 RAW。quick=True 用半尺寸做拖动预览。"""
        if not self._raw_path:
            return
        params = self._current_raw_params()
        self.statusBar().showMessage(
            "RAW 预览更新中..." if quick else "正在按新参数解码 RAW...")
        QApplication.processEvents()
        try:
            from engine.raw import load_raw
            if quick:
                from PIL import Image as PILImage
                preview = load_raw(self._raw_path, params, half_size=True)
                preview = preview.resize(self._original.size, PILImage.BILINEAR)
                self._original = preview
                self._original_fast = make_preview(preview, max_edge=700)
            else:
                self._original_full = load_raw(self._raw_path, params)
                self._original = make_preview(self._original_full)
                self._original_fast = make_preview(self._original_full, max_edge=700)
            self._ai_image_id = None  # 图像内容变了，下次 AI 选区重新 set_image
            self._render()
        except Exception as e:
            QMessageBox.warning(self, "RAW 重新解码失败", str(e))
            self.statusBar().showMessage(f"RAW 重新解码失败：{e}")

    def _on_raw_wb_changed(self, *_):
        if not self._raw_path:
            return
        old = self._raw_params
        self._reprocess_raw(quick=False)
        self._raw_params = self._current_raw_params()
        self._snapshot(self._describe_raw_change(old, self._raw_params))

    def _on_raw_slider_pressed(self):
        self._raw_drag_start = self._current_raw_params()
        self._interacting = True

    def _on_raw_slider_changed(self, _value):
        self._update_raw_labels()
        if not self._raw_path:
            return
        if self._raw_drag_start is not None:
            self._raw_timer.start()  # 鼠标拖动：250ms 后做半尺寸预览
            return
        # 键盘方向键改值没有 pressed/released 信号，直接全尺寸重解码并记历史
        old = self._raw_params
        self._reprocess_raw(quick=False)
        self._raw_params = self._current_raw_params()
        self._snapshot(self._describe_raw_change(old, self._raw_params))

    def _on_raw_slider_released(self):
        self._raw_timer.stop()
        self._interacting = False
        old = self._raw_drag_start
        self._raw_drag_start = None
        if not self._raw_path or old is None:
            return
        self._reprocess_raw(quick=False)
        current = self._current_raw_params()
        self._raw_params = current
        self._snapshot(self._describe_raw_change(old, current))

    def _decode_raw(self, path, params):
        """按给定参数解码 RAW，成功后替换当前图像。"""
        from engine.raw import load_raw
        self.statusBar().showMessage("正在解码 RAW（16-bit 线性处理）...")
        QApplication.processEvents()
        try:
            self._original_full = load_raw(path, params)
        except Exception as e:
            QMessageBox.warning(self, "RAW 解码失败", str(e))
            return False
        return True

    def _goto_raw_adjustments(self):
        """菜单入口：直接切到调整页的 RAW 参数区，不再弹对话框。"""
        if not self._raw_path:
            QMessageBox.information(self, "提示", "当前打开的不是 RAW 文件。")
            return
        self._tabs.setCurrentIndex(0)
        self._raw_group.setFocus()
        self.statusBar().showMessage(f"RAW 参数已在调整页顶部：{self._raw_info}")

    # ---------- 文件与渲染 ----------

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开照片", "",
            "照片和 RAW (*.png *.jpg *.jpeg *.bmp *.webp *.dng *.nef *.cr2 *.cr3 "
            "*.arw *.raf *.rw2 *.orf *.pef);;所有文件 (*)"
        )
        if not path:
            return
        try:
            from engine.raw import is_raw
            if is_raw(path):
                if not self._open_raw(path):
                    return  # RAW 解码失败
                self._raw_group.setVisible(True)
                self._set_raw_controls(self._raw_params)
            else:
                self._raw_path = None
                self._raw_params = None
                self._raw_info = None
                self._raw_action.setEnabled(False)
                self._raw_group.setVisible(False)
                self._original_full = load_rgb(path)
        except Exception as e:
            QMessageBox.warning(self, "打开失败", f"无法打开这张图片：\n{e}")
            return

        # 大图用预览图编辑，避免每次调整都在全分辨率上运算导致卡顿/闪退
        self._original = make_preview(self._original_full)
        # 拖动时用的低清版：长边 700，渲染快约 4 倍，松手后恢复高清
        self._original_fast = make_preview(self._original_full, max_edge=700)
        self._interacting = False
        is_preview = needs_preview(self._original_full)

        self._reset_sliders()
        self._local_drag_start = None
        self._canvas.set_mask(None)
        self._ai_points = []
        self._ai_image_id = None
        self._history = [HistoryStep(
            ZERO_STATE, ZERO_LOCAL, None, "原始状态",
            self._current_image_ref(), None, self._current_raw_params()
        )]
        self._history_index = 0
        self._update_history_actions()
        self._refresh_history_list()
        self._render()
        fw, fh = self._original_full.size
        pw, ph = self._original.size
        self.setWindowTitle(f"AuroraMate - {path.split('/')[-1]}")
        source = f"RAW（{self._raw_info}）" if getattr(self, "_raw_info", None) else "已打开"
        if is_preview:
            self.statusBar().showMessage(
                f"{source}：{fw} × {fh} 像素（编辑预览 {pw} × {ph}，保存时按原尺寸输出）"
            )
        else:
            self.statusBar().showMessage(f"{source}：{fw} × {fh} 像素")

    def _save_image(self):
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "另存为", "", "PNG 图片 (*.png);;JPEG 图片 (*.jpg)")
        if not path:
            return
        try:
            self.statusBar().showMessage("正在按原始尺寸输出，请稍候...")
            QApplication.processEvents()

            # 用全分辨率原图重算，保证画质不损失
            mask = self._canvas.mask()
            full_mask = None
            if mask is not None:
                from PIL import Image as PILImage
                fw, fh = self._original_full.size
                full_mask_img = PILImage.fromarray(
                    (np.clip(mask, 0, 1) * 255).astype(np.uint8), "L"
                ).resize((fw, fh), PILImage.BILINEAR)
                full_mask = np.asarray(full_mask_img).astype(np.float32) / 255.0

            full_result = self._apply_adjustments(self._original_full, full_mask)
            save_image(full_result, path)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"无法保存：\n{e}")
            return
        fw, fh = self._original_full.size
        self.statusBar().showMessage(f"已按 {fw} × {fh} 原尺寸保存到：{path}")
        # 导出也记为一步历史（图像状态未变，用 force 强制记录这条动作）
        self._snapshot(f"导出到 {path}", force=True)

    def _reset_sliders(self):
        for slider in self._sliders.values():
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        for label in self._labels.values():
            label.setText("0")
        self._histogram.set_tones(0, 0, 0)
        self._restore_local(ZERO_LOCAL)
        self._restore_filter(None)

    def _reset(self):
        # 归零所有调整：全局五项 + 直方图色调 + 局部五项 + 滤镜 + 蒙版 + RAW 原始参数
        self._reset_sliders()
        self._local_drag_start = None
        self._canvas.set_mask(None)
        self._ai_points = []
        if self._raw_path:
            from engine.raw import RawParams
            params = RawParams()
            self._set_raw_controls(params)
            self._reprocess_raw(quick=False)
            self._raw_params = params
        self._snapshot("重置全部", force=True)
        self._render()
        self.statusBar().showMessage("已重置所有调整（可 Ctrl+Z 撤销）")

    def _show_original(self):
        if self._original is None:
            return
        self._comparing = True
        self._canvas.set_image(self._original)
        self._histogram.set_image(self._original)
        self.statusBar().showMessage("正在查看原图（松开按钮恢复）")

    def _show_adjusted(self):
        if self._original is None:
            return
        self._comparing = False
        self._render()
        self.statusBar().showMessage("已恢复调整后效果")

    def _on_adjust(self, value):
        sender = self.sender()
        for _name, key, _low, _high in ADJUSTMENTS:
            if sender is self._sliders[key]:
                self._labels[key].setText(str(value))
                break
        if self._interacting:
            self._request_render()  # 拖动中：节流 + 低清
        else:
            self._render()          # 代码设值（重置/撤销）：直接高清

    def _apply_adjustments(self, base, mask):
        """把当前的调整参数应用到给定图像，返回调整后的图。

        base 可以是预览图，也可以是全分辨率原图——预览和保存共用同一套参数。
        mask 需与 base 尺寸一致。
        """
        result = adjust_brightness(base, self._sliders["brightness"].value())
        result = adjust_contrast(result, self._sliders["contrast"].value())
        result = adjust_saturation(result, self._sliders["saturation"].value())
        result = adjust_temperature(result, self._sliders["temperature"].value())
        result = adjust_sharpness(result, self._sliders["sharpness"].value())
        shadows, midtones, highlights = self._histogram.tones()
        result = adjust_tones(result, shadows, midtones, highlights)

        # 滤镜：在全局调整之后、局部蒙版之前套用
        lut = self._get_lut(self._filter_name)
        if lut is not None and self._filter_strength_slider.value() > 0:
            from engine.lut import apply_lut_to_image
            result = apply_lut_to_image(
                result, lut, self._filter_strength_slider.value() / 100.0
            )

        local = self._current_local()
        if mask is not None and any(local):
            # 在全局调整结果上再叠加局部调整，然后只把蒙版区域替换进去
            locally_adjusted = result
            for (_name, key, _low, _high), value in zip(ADJUSTMENTS, local):
                if value:
                    locally_adjusted = ADJUST_FUNCS[key](locally_adjusted, value)
            result = apply_mask(result, locally_adjusted, mask)
        return result

    def _request_render(self):
        """拖动中请求重绘：用定时器合并连续请求，避免每格都渲染。"""
        self._render_timer.start(40)  # 40ms 内只渲染一次

    def _render(self):
        """在预览图上应用调整并显示。拖动中用低清图保证流畅。"""
        if self._original is None:
            return
        # 拖动时用低清图（快 4 倍），松手/静态时用高清预览
        base = self._original_fast if self._interacting else self._original
        if base is None:
            base = self._original

        mask = self._canvas.mask()
        # 低清图的蒙版要按比例缩小，尺寸才匹配
        if self._interacting and mask is not None and base.size != self._original.size:
            from PIL import Image as PILImage
            mask_img = PILImage.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8), "L")
            mask_img = mask_img.resize(base.size, PILImage.BILINEAR)
            mask = np.asarray(mask_img).astype(np.float32) / 255.0

        self._current = self._apply_adjustments(base, mask)
        if not self._comparing:
            self._canvas.set_image(self._current)
            self._histogram.set_image(self._current)

    def _show_about(self):
        QMessageBox.about(self, "关于 AuroraMate", "AuroraMate v0.1\n一个正在成长中的修图软件。")
