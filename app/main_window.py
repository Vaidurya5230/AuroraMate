"""主窗口（app 层）：界面组装与交互逻辑。"""

import logging
import math
import os
import shutil
import sys
import time

import numpy as np
from PySide6.QtCore import Qt, QStandardPaths, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSplitter,
    QSpinBox,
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
    temperature_kelvin_delta,
    temperature_to_kelvin,
)
from engine.crop import PRESETS, apply_crop, crop_mask, fit_ratio_box
from engine.extra import DEFAULT_EXTRA, normalize_extra
from engine.grain import apply_grain_to_image
from engine.hsl import HSL_CHANNELS, adjust_hsl, normalize_hsl_values
from engine.image_io import load_rgb, read_exif, save_image
from engine.lens import (
    LensSelectionRequired,
    exif_lens_hint,
    exif_lens_info,
    lens_summary,
    parse_profile,
)
from engine.mask import apply_mask
from engine.pipeline import (
    apply_geometry,
    apply_pipeline,
    has_geometry,
    strip_geometry,
)
from engine.preview import make_preview, needs_preview
from engine.roi import crop_mask_layers
from engine.vignette import apply_vignette_to_image
from engine.white_balance import (
    apply_white_balance, describe_gains, estimate_white_balance, normalize_gains,
)

from .ai_panel import AIPanelMixin
from .export_mixin import ExportMixin
from .lut_mixin import LutMixin
from .mask_layers import MaskLayer, clone_layers, layers_equal
from .preset_mixin import PresetMixin
from .raw_mixin import RawMixin
from .ui_constants import (
    ADJUSTMENTS,
    ADJUST_FUNCS,
    DEFAULT_EFFECTS,
    EFFECT_NAMES,
    OPEN_EXTS,
    OPEN_FILE_FILTER,
    TONE_LABELS,
    TOOLS,
    ZERO_HSL,
    ZERO_LOCAL,
    ZERO_STATE,
)
from .app_log import log_dir
from .clone_panel import CloneStampMixin
from .extra_panel import ExtraPanelMixin
from .ai_workers import (
    DetailRegionWorker,
    InpaintWorker,
    OutpaintWorker,
    PreviewRenderWorker,
    UpscaleWorker,
    ensure_ai_path as _ensure_ai_path,
)
from .adjust_slider import AdjustSlider, install_wheel_arm_guard
from .canvas import PhotoCanvas
from .export_worker import BatchExportWorker
from .histogram_widget import HistogramWidget
from .history import (
    ADJUST_UNITS,
    MAX_HISTORY_BYTES,
    MAX_HISTORY_STEPS,
    HistoryStep,
    describe_change_delta,
    trim_history,
    trim_history_by_memory,
)
from .settings import (
    add_recent_file,
    clear_recent_files,
    get_last_dir,
    get_settings,
    load_recent_files,
    remove_recent_file,
    set_last_dir,
)
from .update_checker import RELEASES_PAGE, UpdateCheckWorker, is_newer
from .version import app_version

log = logging.getLogger(__name__)

# 三栏宽度范围（像素）：左栏放导航器+历史，右栏放卡片式工作区，中栏画布自适应
LEFT_MIN_WIDTH = 190
LEFT_MAX_WIDTH = 360
LEFT_DEFAULT_WIDTH = 220
RIGHT_MIN_WIDTH = 280
RIGHT_MAX_WIDTH = 560
RIGHT_DEFAULT_MIN = 320
LAYOUT_SETTINGS_VERSION = 2

# 选中的蒙版工具/AI 模式按钮用深色底白字，状态一眼可见
CHECKED_DARK_STYLE = (
    "QPushButton:checked { background-color: #2f3640; color: #ffffff; "
    "border: 1px solid #1e232b; }"
)
AI_MODE_NAMES = {"new": "新选区", "add": "蒙版叠加", "subtract": "从蒙版减"}
# 这些工具都是在蒙版层上绘制/选区，切换出蒙版页时自动退回鼠标移动模式
MASK_PAINT_TOOLS = (
    PhotoCanvas.TOOL_BRUSH,
    PhotoCanvas.TOOL_LINEAR,
    PhotoCanvas.TOOL_RADIAL,
    PhotoCanvas.TOOL_LASSO,
)

def _format_change_delta(name, before, after, prefix=""):
    """兼容旧调用：实际描述逻辑在 app.history。"""
    return describe_change_delta(name, before, after, prefix)


class MainWindow(ExportMixin, RawMixin, PresetMixin, LutMixin,
                  ExtraPanelMixin, AIPanelMixin, CloneStampMixin, QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AuroraMate")
        self.resize(1280, 760)

        self._original = None       # 预览图（界面处理用，长边受限）
        self._original_fast = None  # 拖动时用的低清预览图（长边更小，保证流畅）
        self._original_full = None  # 原始全分辨率图（保存时用）
        # 最原始的图 (full, preview, fast)：打开图片时的快照，仿制图章/AI 消除/降噪
        # 只改当前底图，不改这里；裁剪/旋转/扩图时同步几何变化以保持尺寸对齐。
        # 「按住看原图」与「对比滑杆」左侧显示的都是它。
        self._pristine_ref = None
        self._source_path = None    # 当前图片路径（导出时读取原始 EXIF）
        self._current = None
        self._view_reset_pending = True  # 下次重绘时把画布缩放重置为适应窗口
        self._comparing = False
        self._split_compare_ref = None  # 对比滑杆左侧原图的引用，换图时才重建
        self._interacting = False   # 是否正在拖动（决定用低清还是高清预览）
        # 几何预处理缓存：[(底图引用, 几何签名, 处理结果), ...]
        # 镜头校正 / Upright 只跟底图和几何参数有关，调色变化时直接复用
        self._geo_cache = []
        # 后台预览渲染：大图时避免整条管线卡住界面，只保留最新请求
        self._preview_worker = None
        self._preview_pending = None
        self._preview_seq = 0
        self._async_preview_enabled = True
        # 放大检视的高分辨率细节层：后台按当前视口渲染原图局部
        self._detail_enabled = True
        self._detail_worker = None
        self._detail_pending = None
        self._detail_seq = 0
        self._detail_last_key = None
        self._dirty = False         # 当前编辑自打开/上次导出后是否有改动
        self._batch_worker = None
        self._batch_progress = None
        self._update_worker = None
        self._recent = []

        # 拖动节流：把连续的 valueChanged 合并，避免每格都渲染
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(40)  # 40ms 内的多次请求合并为一次
        self._render_timer.timeout.connect(self._render)

        # 放大检视细节渲染防抖：缩放/平移/参数停止变化一小会儿后再渲染高清区域
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(160)
        self._detail_timer.timeout.connect(self._request_detail_render)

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
        self._hsl_drag_start = None  # HSL 滑块拖拽起点（24 个参数）
        # 界面只有 3 根 HSL 滑块，切换颜色时显示不同通道；完整值存在这里
        self._hsl_values = list(ZERO_HSL)
        self._mask_drag_snapshot = None  # 蒙版拖拽前的副本
        # 多蒙版：每层有独立蒙版数组和局部调整参数，画布编辑当前选中层
        self._mask_layers = []
        self._active_mask_index = -1
        self._mask_name_counter = 0
        # 蒙版页操作模式：蒙版工具 / AI 选区 / 鼠标；记住最近用的蒙版工具
        self._last_mask_tool = PhotoCanvas.TOOL_BRUSH
        self._last_edit_tool = PhotoCanvas.TOOL_BRUSH

        # AI 选区状态：SAM 懒加载，避免每次启动都把大模型读进内存
        self._ai_segmenter = None
        self._ai_points = []        # 当前选区的点提示 [(x, y, label)]，label=1 选中 / 0 排除
        self._ai_image_id = None    # 已喂给 SAM 的预览图 id，换图/裁剪后重新 set_image
        self._ai_busy = False       # 分割进行中，防止连点

        self._init_ai_state()
        self._init_extra_state()
        self._init_clone_state()
        self._wheel_arm_guard = install_wheel_arm_guard(self)

        # 滤镜状态：LUT 预设懒加载，当前选中项 + 强度
        self._luts = {}             # 显示名 -> LUT 对象
        self._filter_name = None   # 当前选中的预设名，None 表示无滤镜
        self._filter_strength = 10  # 实际强度以滑块为准，选滤镜时默认 10%
        # 用户自定义 LUT 目录（打包成 exe 后也可写），放 .cube 后点刷新即可套用
        self._user_luts_dir = self._get_user_luts_dir()
        # 调色配方：名字 -> 文件路径，与 LUT 目录同一个父级
        self._presets = {}

        # RAW 状态：当前打开的 RAW 路径和解码参数，供调整页 RAW 参数重新解码
        self._raw_path = None
        self._raw_params = None    # engine.raw.RawParams 实例
        self._raw_info = None      # 相机品牌与尺寸描述

        # 一键白平衡增益 (R, G, B)，None 表示未启用；跟着历史与配方走
        self._wb_gains = None

        # 效果页（暗角/颗粒）拖拽起点与上一次的值，松开/键盘改值时生成增量历史
        self._effect_drag_start = None
        self._effect_last_values = tuple(DEFAULT_EFFECTS)

        # 中间：画布 + 直方图
        self._canvas = PhotoCanvas()
        self._canvas.setText("还没打开照片\n用菜单 文件 → 打开 选一张图")
        self._canvas.maskDragStarted.connect(self._on_mask_drag_started)
        self._canvas.guideDrawn.connect(self._on_upright_guide_drawn)
        self._canvas.focusPicked.connect(self._on_focus_picked)
        self._canvas.cloneSourcePicked.connect(self._on_clone_source_picked)
        self._canvas.cloneStrokeStarted.connect(self._on_clone_stroke_started)
        self._canvas.cloneStrokeMoved.connect(self._on_clone_stroke_moved)
        self._canvas.cloneStrokeFinished.connect(self._on_clone_stroke_finished)
        self._canvas.cloneNeedsSource.connect(self._on_clone_needs_source)
        self._canvas.viewChanged.connect(self._on_canvas_view_changed)
        self._canvas.maskChanged.connect(self._on_mask_changed)
        self._canvas.maskDragFinished.connect(self._on_mask_drag_finished)
        self._canvas.aiClickRequested.connect(self._on_ai_click)
        self._histogram = HistogramWidget()
        self._histogram.tonesChanged.connect(self._on_tones_changed)
        self._histogram.dragStarted.connect(self._on_tone_drag_started)
        self._histogram.dragFinished.connect(self._on_tone_drag_finished)

        # 画布上方的缩放工具条：与蒙版工具分开，避免和 AI 单击选主体混淆
        zoom_row = QHBoxLayout()
        fit_btn = QPushButton("适应窗口")
        fit_btn.clicked.connect(self._canvas.reset_zoom)
        zoom_row.addWidget(fit_btn)
        zoom_row.addStretch()
        self._zoom_label = QLabel("适应窗口")
        zoom_row.addWidget(self._zoom_label)
        self._canvas.zoomChanged.connect(self._on_zoom_changed)

        center = QVBoxLayout()
        center.addLayout(zoom_row)
        center.addWidget(self._canvas, stretch=1)
        center.addWidget(self._histogram)

        # 右侧：功能分页（调整 / 裁剪 / 蒙版 / 滤镜 / 效果 / AI 功能）
        self._tabs = QTabWidget()

        # ===== 分页 1：调整 =====
        adjust_page = QWidget()
        adjust_layout = QVBoxLayout(adjust_page)

        # 调色配方：把当前这套参数存成 JSON，随时复用 / 批量套用
        self._user_presets_dir = os.path.join(
            os.path.dirname(self._user_luts_dir), "Presets"
        )
        preset_group = QGroupBox("调色配方")
        preset_layout = QVBoxLayout(preset_group)
        preset_row = QHBoxLayout()
        self._preset_choice = QComboBox()
        self._preset_choice.currentIndexChanged.connect(self._on_preset_choice_changed)
        self._save_preset_button = QPushButton("保存")
        self._save_preset_button.setFixedWidth(56)
        self._save_preset_button.setToolTip("把当前全套参数保存为配方 JSON")
        self._save_preset_button.clicked.connect(self._save_current_preset)
        self._delete_preset_button = QPushButton("删除")
        self._delete_preset_button.setFixedWidth(56)
        self._delete_preset_button.clicked.connect(self._delete_current_preset)
        preset_row.addWidget(self._preset_choice, stretch=1)
        preset_row.addWidget(self._save_preset_button)
        preset_row.addWidget(self._delete_preset_button)
        preset_layout.addLayout(preset_row)
        preset_io_row = QHBoxLayout()
        self._import_preset_button = QPushButton("导入")
        self._import_preset_button.setFixedWidth(56)
        self._import_preset_button.setToolTip("把别人分享的配方 JSON 导入到配方列表")
        self._import_preset_button.clicked.connect(self._import_preset)
        self._export_preset_button = QPushButton("导出")
        self._export_preset_button.setFixedWidth(56)
        self._export_preset_button.setToolTip("把当前全部参数导出成配方 JSON 分享或备份")
        self._export_preset_button.clicked.connect(self._export_preset)
        preset_io_row.addWidget(self._import_preset_button)
        preset_io_row.addWidget(self._export_preset_button)
        preset_io_row.addStretch()
        preset_layout.addLayout(preset_io_row)
        adjust_layout.addWidget(preset_group)

        # 一键白平衡：自动找画面里“应该灰”的区域，算出 RGB 补偿增益
        wb_group = QGroupBox("一键白平衡")
        wb_row = QHBoxLayout(wb_group)
        self._auto_wb_button = QPushButton("自动校正偏色")
        self._auto_wb_button.setToolTip(
            "对当前画面自动校正偏色；RAW 底层白平衡仍可在上方单独细调。"
        )
        self._auto_wb_button.clicked.connect(self._auto_white_balance)
        self._clear_wb_button = QPushButton("清除")
        self._clear_wb_button.clicked.connect(self._clear_white_balance)
        self._wb_label = QLabel("未启用")
        wb_row.addWidget(self._auto_wb_button)
        wb_row.addWidget(self._clear_wb_button)
        wb_row.addWidget(self._wb_label, stretch=1)
        adjust_layout.addWidget(wb_group)
        self._build_auto_tone_group(adjust_layout)

        # RAW 原始参数：只在打开 RAW 时显示，改动会重新解码底层图像
        from engine.raw import DEMOSAIC_LABELS, DEMOSAIC_MODES, WB_LABELS, WB_MODES
        self._raw_group = QGroupBox("RAW 原始参数")
        self._raw_group.setToolTip("改动后按新参数重新解码 RAW；每项都可撤销并随配方保存")
        raw_form = QFormLayout(self._raw_group)
        self._raw_wb_combo = QComboBox()
        for mode in WB_MODES:
            self._raw_wb_combo.addItem(WB_LABELS[mode], mode)
        self._raw_wb_combo.currentIndexChanged.connect(self._on_raw_wb_changed)
        raw_form.addRow("白平衡", self._raw_wb_combo)
        self._raw_demosaic_combo = QComboBox()
        for mode in DEMOSAIC_MODES:
            self._raw_demosaic_combo.addItem(DEMOSAIC_LABELS[mode], mode)
        self._raw_demosaic_combo.currentIndexChanged.connect(self._on_raw_wb_changed)
        raw_form.addRow("去马赛克算法", self._raw_demosaic_combo)

        self._raw_sliders = {}
        self._raw_labels = {}
        raw_specs = (
            ("exposure", "曝光补偿", -30, 30, 0),
            ("highlight_recover", "高光压缩", 0, 100, 0),
            ("tone_strength", "胶片曲线", 0, 100, 100),
        )
        for key, caption, low, high, default in raw_specs:
            slider = AdjustSlider(Qt.Horizontal)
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

        # 基础调整：亮度 / 对比度 / 饱和度 / 色温 / 锐化
        basic_group = QGroupBox("基础")
        self._basic_group = basic_group
        basic_layout = QVBoxLayout(basic_group)
        self._sliders = {}
        self._labels = {}
        for _name, key, low, high in ADJUSTMENTS:
            self._sliders[key] = self._make_slider(low, high)
            self._labels[key] = QLabel("0")
            basic_layout.addLayout(self._slider_row(_name, self._sliders[key], self._labels[key]))
            if key == "temperature":
                self._temp_label = QLabel("当前色温：5500 K")
                self._temp_label.setStyleSheet("color: #666;")
                self._temp_label.setToolTip(
                    "按色温滑块换算：0 = 5500K（日光），-100 = 2500K（暖），+100 = 12000K（冷）。"
                )
                basic_layout.addWidget(self._temp_label)
        self._update_temperature_label()
        # 清晰度与去雾紧跟在锐化后面，同属「基础」分组
        self._build_basic_extra_sliders(basic_layout)
        adjust_layout.addWidget(basic_group)

        self._reset_button = QPushButton("重置")
        self._reset_button.setToolTip("把所有调整恢复到原始状态")
        self._reset_button.clicked.connect(self._reset)
        self._compare_button = QPushButton("按住看原图")
        self._compare_button.pressed.connect(self._show_original)
        self._compare_button.released.connect(self._show_adjusted)
        self._split_button = QPushButton("对比滑杆")
        self._split_button.setCheckable(True)
        self._split_button.setToolTip("打开后拖动画面中间的竖线：左侧原图，右侧调整后")
        self._split_button.toggled.connect(self._on_split_toggled)

        # HSL 分区调色：并入调整页底部，和 AI 降噪一样用分组框框起来
        hsl_group = QGroupBox("HSL 分区调色")
        self._hsl_group = hsl_group
        hsl_layout = QVBoxLayout(hsl_group)
        hsl_hint = QLabel("按颜色分别调色；相邻颜色自动平滑过渡。")
        hsl_hint.setWordWrap(True)
        hsl_layout.addWidget(hsl_hint)

        self._hsl_channel_combo = QComboBox()
        for _key, label, _hue in HSL_CHANNELS:
            self._hsl_channel_combo.addItem(label, _key)
        self._hsl_channel_combo.currentIndexChanged.connect(
            self._on_hsl_channel_changed
        )
        hsl_layout.addWidget(self._hsl_channel_combo)

        self._hsl_sliders = {}
        self._hsl_labels = {}
        for caption, part in (("色相", "h"), ("饱和度", "s"), ("明亮度", "l")):
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(0)
            slider.valueChanged.connect(self._on_hsl_changed)
            slider.sliderPressed.connect(self._on_hsl_pressed)
            slider.sliderReleased.connect(self._on_hsl_released)
            value_label = QLabel("0")
            self._hsl_sliders[part] = slider
            self._hsl_labels[part] = value_label
            hsl_layout.addLayout(self._slider_row(caption, slider, value_label))

        hsl_button_row = QHBoxLayout()
        self._hsl_reset_color = QPushButton("此颜色归零")
        self._hsl_reset_color.clicked.connect(self._reset_current_hsl)
        self._hsl_reset_all = QPushButton("全部归零")
        self._hsl_reset_all.clicked.connect(self._reset_all_hsl)
        hsl_button_row.addWidget(self._hsl_reset_color)
        hsl_button_row.addWidget(self._hsl_reset_all)
        hsl_layout.addLayout(hsl_button_row)

        hsl_note = QLabel(
            "色相/饱和度/明亮度范围为 -100~100。调整结果会存进配方，"
            "保存时按原图尺寸重算。"
        )
        hsl_note.setWordWrap(True)
        hsl_note.setStyleSheet("color: #888;")
        hsl_layout.addWidget(hsl_note)
        adjust_layout.addWidget(hsl_group)

        self._build_extra_controls(adjust_layout)

        adjust_layout.addStretch()
        self._adjust_page = adjust_page
        adjust_scroll = QScrollArea()
        adjust_scroll.setWidgetResizable(True)
        adjust_scroll.setWidget(adjust_page)
        self._tabs.addTab(adjust_scroll, "调整")

        # ===== 蒙版页（稍后在裁剪页之后加入分页栏）=====
        mask_page = QWidget()
        mask_layout = QVBoxLayout(mask_page)
        self._tool_group = QButtonGroup()
        # 关闭按钮移除后没有默认互斥项，勾选状态完全由 _select_tool 统一管理
        self._tool_group.setExclusive(False)
        self._tool_buttons = {}
        # AI 选区单独一行，突出显示（点一下就选中物体，不用手涂）
        for name, tool in TOOLS:
            if tool != PhotoCanvas.TOOL_AI:
                continue
            ai_btn = QPushButton("AI 选区 · 点物体选中它")
            ai_btn.setToolTip("左键点击物体自动选中；Shift+左键排除某块")
            ai_btn.setCheckable(True)
            ai_btn.setStyleSheet(CHECKED_DARK_STYLE)
            ai_btn.clicked.connect(lambda checked, t=tool: self._select_tool(t))
            self._tool_group.addButton(ai_btn)
            self._tool_buttons[tool] = ai_btn
            mask_layout.addWidget(ai_btn)

        ai_hint = QLabel(
            "单击=选中物体；按住拖动=补画/擦除（方向看下方模式，Shift 反转）；"
            "选中后拖局部滑块只调整当前蒙版圈出的部分。"
        )
        ai_hint.setWordWrap(True)
        ai_hint.setStyleSheet("color: #888;")
        mask_layout.addWidget(ai_hint)

        # 操作模式：在蒙版工具 / AI 选区 / 鼠标（移动图片）之间切换
        mode_sel_row = QHBoxLayout()
        mode_sel_row.addWidget(QLabel("操作模式"))
        self._mask_mode_combo = QComboBox()
        for label, key in (("蒙版", "mask"), ("AI 选区", "ai"), ("鼠标", "mouse")):
            self._mask_mode_combo.addItem(label, key)
        self._mask_mode_combo.setToolTip(
            "蒙版：用渐变/画笔/套索绘制；AI 选区：点物体自动选中；"
            "鼠标：拖动平移图片、滚轮缩放（切换出蒙版页会自动回到鼠标）"
        )
        self._mask_mode_combo.currentIndexChanged.connect(self._on_mask_mode_changed)
        mode_sel_row.addWidget(self._mask_mode_combo, stretch=1)
        mask_layout.addLayout(mode_sel_row)

        # 一键选区：天空 / 人物（不用手动点，算法自动找提示点）
        quick_row = QHBoxLayout()
        self._sky_btn = QPushButton("一键选天空")
        self._sky_btn.clicked.connect(self._on_select_sky)
        self._person_btn = QPushButton("一键选人物")
        self._person_btn.clicked.connect(self._on_select_person)
        quick_row.addWidget(self._sky_btn)
        quick_row.addWidget(self._person_btn)
        mask_layout.addLayout(quick_row)

        # AI 消除：用当前蒙版圈出的区域作为要擦掉的内容
        self._inpaint_button = QPushButton("AI 消除 · 擦掉选中区域")
        self._inpaint_button.setEnabled(self._inpaint_available)
        if self._inpaint_available:
            self._inpaint_button.setToolTip(
                "先用 AI 选区或画笔圈出要擦掉的东西，再点这里；推理约几秒，可 Ctrl+Z 撤销。"
            )
        else:
            self._inpaint_button.setToolTip(
                "AI 消除需要源码版，以及 ai/models/lama_fp32.onnx 和 onnxruntime；打包版暂不包含。"
            )
        self._inpaint_button.clicked.connect(self._on_ai_inpaint)
        mask_layout.addWidget(self._inpaint_button)
        inpaint_hint = QLabel(
            "消除后会把修复结果变成新底图，蒙版自动清空；调色、滤镜和导出照常叠加。"
        )
        inpaint_hint.setWordWrap(True)
        inpaint_hint.setStyleSheet("color: #888;")
        mask_layout.addWidget(inpaint_hint)

        # AI 选区与当前蒙版的合成方式：默认「蒙版叠加」，新选区则新建一层蒙版
        self._ai_mode = "add"  # new / add / subtract
        self._ai_mode_group = QButtonGroup()
        self._ai_mode_buttons = {}
        mode_row = QHBoxLayout()
        for label, mode in (("新选区", "new"), ("蒙版叠加", "add"), ("从蒙版减", "subtract")):
            mb = QPushButton(label)
            mb.setCheckable(True)
            mb.setChecked(mode == self._ai_mode)
            mb.setStyleSheet(CHECKED_DARK_STYLE)
            mb.clicked.connect(lambda checked, m=mode: self._set_ai_mode(m))
            self._ai_mode_group.addButton(mb)
            self._ai_mode_buttons[mode] = mb
            mode_row.addWidget(mb)
        mask_layout.addLayout(mode_row)

        # 蒙版工具按钮排成两行，收窄卡片宽度（避免右栏默认过宽）
        tool_row = QGridLayout()
        tool_row.setHorizontalSpacing(6)
        tool_row.setVerticalSpacing(6)
        tool_buttons = []
        for name, tool in TOOLS:
            if tool == PhotoCanvas.TOOL_AI:
                continue
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setStyleSheet(CHECKED_DARK_STYLE)
            btn.clicked.connect(lambda checked, t=tool: self._select_tool(t))
            self._tool_group.addButton(btn)
            self._tool_buttons[tool] = btn
            tool_buttons.append(btn)
        for i, btn in enumerate(tool_buttons):
            tool_row.addWidget(btn, i // 2, i % 2)
        mask_layout.addLayout(tool_row)

        # 已有蒙版列表：可勾选可见性、切换当前编辑对象、新建/重命名/删除
        mask_group = QGroupBox("蒙版")
        self._mask_group = mask_group
        mask_group_layout = QVBoxLayout(mask_group)
        self._mask_list = QListWidget()
        self._mask_list.setMinimumHeight(64)
        self._mask_list.setMaximumHeight(110)
        self._mask_list.setToolTip("勾选控制是否生效；单击切换当前编辑的蒙版")
        self._mask_list.currentRowChanged.connect(self._on_mask_row_changed)
        self._mask_list.itemChanged.connect(self._on_mask_item_changed)
        mask_group_layout.addWidget(self._mask_list)
        mask_btn_row = QHBoxLayout()
        self._new_mask_button = QPushButton("新建")
        self._new_mask_button.setToolTip("新建一个空蒙版，用画笔或渐变绘制")
        self._new_mask_button.clicked.connect(self._on_new_mask_clicked)
        self._rename_mask_button = QPushButton("重命名")
        self._rename_mask_button.clicked.connect(self._on_rename_mask_clicked)
        self._delete_mask_button = QPushButton("删除")
        self._delete_mask_button.clicked.connect(self._on_delete_mask_clicked)
        for btn in (self._new_mask_button, self._rename_mask_button,
                    self._delete_mask_button):
            mask_btn_row.addWidget(btn)
        mask_group_layout.addLayout(mask_btn_row)
        mask_layout.addWidget(mask_group)

        # 局部调整：亮度/对比度/饱和度/色温/锐化，只作用于蒙版选中的区域
        self._local_sliders = {}
        self._local_labels = {}
        for name, key, low, high in ADJUSTMENTS:
            slider = AdjustSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(0)
            slider.valueChanged.connect(self._on_local_changed)
            slider.sliderPressed.connect(self._on_local_pressed)
            slider.sliderReleased.connect(self._on_local_released)
            label = QLabel("0")
            self._local_sliders[key] = slider
            self._local_labels[key] = label
            mask_layout.addLayout(self._slider_row(f"局部{name}", slider, label))

        self._brush_slider = AdjustSlider(Qt.Horizontal)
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
        self._show_mask_button.setStyleSheet(CHECKED_DARK_STYLE)
        self._show_mask_button.toggled.connect(self._canvas.set_show_mask)
        mask_row.addWidget(self._show_mask_button)
        mask_layout.addLayout(mask_row)
        mask_layout.addStretch()

        # ===== 裁剪页（排在蒙版之前）=====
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
        self._build_transform_controls(crop_layout)
        crop_layout.addStretch()
        self._crop_tab_index = self._tabs.addTab(crop_page, "裁剪")
        self._tabs.addTab(mask_page, "蒙版")
        self._refresh_mask_list()

        # ===== 分页：滤镜 =====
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
        self._luts_path_label = QLabel("滤镜文件夹：文档/AuroraMate/LUTs（可增删 .cube 后点「刷新」）")
        self._luts_path_label.setWordWrap(True)
        self._luts_path_label.setStyleSheet("color: #888;")
        self._luts_path_label.setToolTip(f"完整路径：\n{self._user_luts_dir}")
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

        self._luts_hint = QLabel("默认 5 款来自 spektrafilm（CC BY-SA 4.0），首次启动已复制到上面的文件夹；"
                                "可直接改文件内容或增删 .cube，点「刷新」生效。")
        self._luts_hint.setWordWrap(True)
        self._luts_hint.setStyleSheet("color: #888;")
        filter_layout.addWidget(self._luts_hint)
        self._tabs.addTab(filter_page, "滤镜")

        # ===== 分页：效果（镜头校正 + 暗角 + 颗粒）=====
        effects_page = QWidget()
        effects_layout = QVBoxLayout(effects_page)

        # 镜头校正：导入 Adobe .lcp / lensfun .xml 配置文件，自动应用畸变与暗角修正
        lens_group = QGroupBox("镜头校正")
        self._lens_group = lens_group
        lens_layout = QVBoxLayout(lens_group)
        self._lens_name_label = QLabel(self._lens_label_text(None))
        self._lens_name_label.setWordWrap(True)
        lens_layout.addWidget(self._lens_name_label)
        # 内置镜头库：随程序打包的 lensfun 数据库，输入型号搜索/选中即应用
        self._lens_combo = QComboBox()
        self._lens_combo.setEditable(True)
        self._lens_combo.setInsertPolicy(QComboBox.NoInsert)
        # 不按最长的镜头名撑开下拉框，否则会把右栏撑出横向滚动条
        self._lens_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._lens_combo.setMinimumContentsLength(12)
        self._lens_combo.setToolTip("从内置镜头库（lensfun，CC BY-SA 3.0）选择镜头，输入型号片段可搜索")
        self._lens_combo.lineEdit().setPlaceholderText("内置镜头库：输入型号搜索 / 选择镜头…")
        self._lens_combo.lineEdit().setClearButtonEnabled(True)
        try:
            from engine.lens_db import all_lens_names
            _lens_names = all_lens_names()
        except Exception:
            log.exception("加载内置镜头库失败")
            _lens_names = []
        self._lens_combo.addItems(_lens_names)
        self._lens_combo.setCurrentIndex(-1)
        _lens_completer = QCompleter(_lens_names, self._lens_combo)
        _lens_completer.setCaseSensitivity(Qt.CaseInsensitive)
        _lens_completer.setFilterMode(Qt.MatchContains)
        _lens_completer.setCompletionMode(QCompleter.PopupCompletion)
        self._lens_combo.setCompleter(_lens_completer)
        self._lens_combo.activated.connect(self._on_lens_combo_activated)
        self._lens_combo.lineEdit().returnPressed.connect(self._on_lens_combo_text)
        lens_layout.addWidget(self._lens_combo)
        lens_buttons = QHBoxLayout()
        self._import_lens_button = QPushButton("导入镜头文件...")
        self._import_lens_button.setToolTip(
            "导入 Adobe Camera Raw 的 .lcp 镜头配置文件，或 lensfun 的 .xml"
        )
        self._import_lens_button.clicked.connect(self._on_import_lens)
        self._clear_lens_button = QPushButton("清除")
        self._clear_lens_button.clicked.connect(self._on_clear_lens)
        lens_buttons.addWidget(self._import_lens_button)
        lens_buttons.addWidget(self._clear_lens_button)
        lens_layout.addLayout(lens_buttons)
        self._lens_sliders = {}
        self._lens_labels = {}
        for name, key in (("畸变校正", "distortion"), ("暗角校正", "vignette")):
            slider = self._make_slider(0, 100)
            slider.setValue(100)
            label = QLabel("100%")
            slider.valueChanged.connect(
                lambda value, k=key: self._on_lens_slider_changed(value, k)
            )
            slider.sliderPressed.connect(self._on_lens_pressed)
            slider.sliderReleased.connect(self._on_lens_released)
            self._lens_sliders[key] = slider
            self._lens_labels[key] = label
            lens_layout.addLayout(self._slider_row(name, slider, label))
        lens_hint = QLabel("打开照片时会按 EXIF 镜头型号与焦距自动匹配内置镜头库并校正；"
                           "也可从上方选镜头或导入 .lcp/.xml；强度 0 可临时关闭该项。")
        lens_hint.setWordWrap(True)
        lens_hint.setStyleSheet("color: #888;")
        lens_layout.addWidget(lens_hint)
        effects_layout.addWidget(lens_group)
        self._apply_lens_controls(None)

        # 镜头模糊（景深虚化）：按景深图虚化失焦区域，类 Lightroom Lens Blur
        self._build_lens_blur_controls(effects_layout)

        effects_layout.addWidget(QLabel("暗角 / 晕影（只压暗边缘，中心不变）"))
        self._vignette_sliders = {}
        self._vignette_labels = {}
        for name, key, default in (
            ("强度", "strength", 0), ("范围", "radius", 50), ("柔和度", "softness", 50),
        ):
            slider = self._make_slider(0, 100)
            slider.setValue(default)
            label = QLabel(str(default))
            slider.valueChanged.connect(
                lambda value, k=key: self._on_effect_changed(value, "v", k)
            )
            slider.sliderPressed.connect(self._on_effect_pressed)
            slider.sliderReleased.connect(lambda: self._on_effect_released("v"))
            self._vignette_sliders[key] = slider
            self._vignette_labels[key] = label
            effects_layout.addLayout(self._slider_row(name, slider, label))
        self._reset_vignette_button = QPushButton("暗角归零")
        self._reset_vignette_button.clicked.connect(self._reset_vignette)
        effects_layout.addWidget(self._reset_vignette_button)

        effects_layout.addWidget(QLabel("胶片颗粒（预览与导出使用同一份颗粒）"))
        self._grain_sliders = {}
        self._grain_labels = {}
        for name, key, low, high, default in (
            ("强度", "strength", 0, 100, 0),
            ("颗粒大小", "size", 1, 4, 2),
            ("色彩程度", "colorize", 0, 100, 0),
        ):
            slider = self._make_slider(low, high)
            slider.setValue(default)
            label = QLabel(str(default))
            slider.valueChanged.connect(
                lambda value, k=key: self._on_effect_changed(value, "g", k)
            )
            slider.sliderPressed.connect(self._on_effect_pressed)
            slider.sliderReleased.connect(lambda: self._on_effect_released("g"))
            self._grain_sliders[key] = slider
            self._grain_labels[key] = label
            effects_layout.addLayout(self._slider_row(name, slider, label))
        self._reset_grain_button = QPushButton("颗粒归零")
        self._reset_grain_button.clicked.connect(self._reset_grain)
        effects_layout.addWidget(self._reset_grain_button)
        effects_layout.addStretch()

        # 内容较多，放进滚动区，小窗口也不会截断下方控件
        effects_scroll = QScrollArea()
        effects_scroll.setWidgetResizable(True)
        effects_scroll.setWidget(effects_page)
        self._effects_tab_index = self._tabs.addTab(effects_scroll, "效果")

        # 修饰页（仿制图章）；放在效果之后、AI 功能之前
        self._clone_tab_index = self._build_clone_page()

        self._build_ai_page()
        self._mask_tab_index = self._tabs.indexOf(mask_page)
        self._last_tab_index = self._tabs.currentIndex()
        self._tabs.currentChanged.connect(self._on_tab_changed)

        self._load_filter_presets()
        self._load_preset_list()

        # 左侧：导航器在上、历史步骤在下，常驻显示，切换右侧分页不受影响
        left_widget = QWidget()
        left_panel = QVBoxLayout(left_widget)
        left_panel.setContentsMargins(8, 8, 8, 8)
        left_panel.setSpacing(6)
        self._nav_title = QLabel("导航器")
        left_panel.addWidget(self._nav_title)
        # 导航器从画布浮窗移到左栏；加入布局会自动改父控件，画布不再负责定位
        self._nav_widget = self._canvas.navigator()
        left_panel.addWidget(self._nav_widget, 0, Qt.AlignHCenter)
        # 原图对比与重置按钮放在导航器下方、历史记录上方，切换右侧分页也常驻可见
        left_panel.addSpacing(10)
        left_panel.addWidget(self._reset_button)
        left_panel.addWidget(self._compare_button)
        left_panel.addWidget(self._split_button)
        left_panel.addSpacing(14)  # 历史记录往下移一点，和按钮组拉开距离
        left_panel.addWidget(QLabel("历史步骤"))
        self._history_list = QListWidget()
        self._history_list.currentRowChanged.connect(self._on_history_clicked)
        left_panel.addWidget(self._history_list, stretch=1)
        self._left_widget = left_widget
        left_widget.setMinimumWidth(LEFT_MIN_WIDTH)
        left_widget.setMaximumWidth(LEFT_MAX_WIDTH)

        center_widget = QWidget()
        center_widget.setLayout(center)
        self._center_widget = center_widget

        # 右侧：工作区分页（调整 / 裁剪 / 蒙版 / 滤镜 / 效果 / AI 功能）
        right_panel = QVBoxLayout()
        right_panel.addWidget(self._tabs)
        right_widget = QWidget()
        right_widget.setLayout(right_panel)
        self._right_widget = right_widget
        right_widget.setMinimumWidth(RIGHT_MIN_WIDTH)
        right_widget.setMaximumWidth(RIGHT_MAX_WIDTH)

        # 三栏都放进可拖动分隔条：左栏 / 画布+直方图 / 右栏
        self._main_splitter = QSplitter(Qt.Horizontal)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(6)
        self._main_splitter.addWidget(left_widget)
        self._main_splitter.addWidget(center_widget)
        self._main_splitter.addWidget(right_widget)
        self._main_splitter.setStretchFactor(0, 0)
        self._main_splitter.setStretchFactor(1, 1)
        self._main_splitter.setStretchFactor(2, 0)
        default_right = self._default_right_width()
        default_left = LEFT_DEFAULT_WIDTH
        self._main_splitter.setSizes([
            default_left,
            max(300, self.width() - default_left - default_right),
            default_right,
        ])
        self._main_splitter.setStyleSheet(
            "QSplitter::handle { background: #e5e7eb; }"
            "QSplitter::handle:hover { background: #93c5fd; }"
        )

        # 整个窗口由三栏分隔条占满
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._main_splitter)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.setAcceptDrops(True)
        self._create_menu()
        self._recent = load_recent_files()
        self._refresh_recent_menu()
        self._restore_settings()
        self._update_history_actions()
        self._refresh_history_list()
        # 默认进入鼠标模式（移动图片/滚轮缩放），避免一上来就是蒙版画笔
        self._select_tool(PhotoCanvas.TOOL_ZOOM)
        self.statusBar().showMessage("就绪")

    def _make_slider(self, low, high):
        slider = AdjustSlider(Qt.Horizontal)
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
        self._recent_menu = file_menu.addMenu("最近打开")
        batch_action = QAction("批量导出文件夹...", self)
        batch_action.triggered.connect(self._batch_export)
        file_menu.addAction(batch_action)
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
        edit_menu.addSeparator()
        copy_action = QAction("复制调整参数", self)
        copy_action.setShortcut("Ctrl+Shift+C")
        copy_action.triggered.connect(self._copy_adjustments)
        edit_menu.addAction(copy_action)
        paste_action = QAction("粘贴调整参数", self)
        paste_action.setShortcut("Ctrl+Shift+V")
        paste_action.triggered.connect(self._paste_adjustments)
        edit_menu.addAction(paste_action)

        view_menu = self.menuBar().addMenu("视图")
        zoom_in_action = QAction("放大", self)
        zoom_in_action.setShortcuts([QKeySequence("+"), QKeySequence("=")])
        zoom_in_action.triggered.connect(self._canvas.zoom_in)
        view_menu.addAction(zoom_in_action)
        zoom_out_action = QAction("缩小", self)
        zoom_out_action.setShortcut("-")
        zoom_out_action.triggered.connect(self._canvas.zoom_out)
        view_menu.addAction(zoom_out_action)
        fit_action = QAction("适应窗口", self)
        fit_action.setShortcut("0")
        fit_action.triggered.connect(self._canvas.reset_zoom)
        view_menu.addAction(fit_action)
        actual_action = QAction("实际大小 1:1", self)
        actual_action.setShortcut("1")
        actual_action.triggered.connect(self._canvas.zoom_actual)
        view_menu.addAction(actual_action)

        help_menu = self.menuBar().addMenu("帮助")
        shortcuts_action = QAction("快捷键一览", self)
        shortcuts_action.setShortcut("F1")
        shortcuts_action.triggered.connect(self._show_shortcuts)
        help_menu.addAction(shortcuts_action)
        update_action = QAction("检查更新", self)
        update_action.triggered.connect(self._check_updates)
        help_menu.addAction(update_action)
        log_action = QAction("打开日志文件夹", self)
        log_action.triggered.connect(self._open_log_folder)
        help_menu.addAction(log_action)
        help_menu.addSeparator()
        about_action = QAction("关于 AuroraMate", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # ---------- 全局调整 ----------

    def _current_state(self):
        sliders = tuple(self._sliders[key].value() for _n, key, _l, _h in ADJUSTMENTS)
        return sliders + self._histogram.tones()

    def _update_temperature_label(self):
        """把色温滑块的相对值换算成 Kelvin，实时显示在调整页。"""
        value = self._sliders["temperature"].value()
        self._temp_label.setText(f"当前色温：{temperature_to_kelvin(value)} K")

    @staticmethod
    def _describe_change(old, new):
        names = [a[0] for a in ADJUSTMENTS] + list(TONE_LABELS)
        parts = []
        for name, before, after in zip(names, old, new):
            text = _format_change_delta(name, before, after)
            if text:
                parts.append(text)
        return "，".join(parts) if parts else "调整"

    def _current_image_ref(self):
        return (self._original_full, self._original, self._original_fast)

    def _current_pristine_ref(self):
        return self._pristine_ref

    def _pristine_preview(self):
        """按住看原图 / 对比滑杆左侧使用的「最原始的图」预览。

        仿制图章、AI 消除/降噪、RAW 重解码只改当前底图，不影响这里；只有当
        裁剪/旋转/扩图等几何操作后才会同步更新。快照缺失或尺寸对不上时退回
        当前底图，保持旧行为。
        """
        pristine = self._pristine_ref
        if pristine is not None and len(pristine) >= 2 and pristine[1] is not None:
            img = pristine[1]
            if self._original is None or img.size == self._original.size:
                return img
        return self._original

    def _pad_pristine_for_outpaint(self, pad_x, pad_y):
        """AI 扩图扩大画布后，把最原始图像放到同样大小的画布中央（四周补黑）。"""
        pristine = self._pristine_ref
        if not pristine or pristine[0] is None:
            return
        pad_x, pad_y = int(pad_x), int(pad_y)
        if pad_x <= 0 and pad_y <= 0:
            return
        from PIL import Image as PILImage
        img = pristine[0].convert("RGB")
        out = PILImage.new(
            "RGB", (img.width + 2 * pad_x, img.height + 2 * pad_y), (0, 0, 0),
        )
        out.paste(img, (pad_x, pad_y))
        self._pristine_ref = (out, make_preview(out), make_preview(out, max_edge=700))

    def _snapshot(self, label, force=False):
        """把当前完整状态（全局滑块+局部参数组+多蒙版+图像引用）记为一步历史。"""
        state = self._current_state()
        local = self._current_local()
        filt = self._current_filter()
        layers = clone_layers(self._mask_layers)
        active = self._active_mask_layer()
        if active is not None and active.mask is not None:
            mask = np.array(active.mask, dtype=np.float32)
            step_masks = layers
        elif not self._mask_layers and self._canvas.mask() is not None:
            # 兼容直接往画布写单蒙版的旧调用方式
            mask = np.array(self._canvas.mask(), dtype=np.float32)
            step_masks = None
        else:
            mask = None
            step_masks = layers
        image_ref = self._current_image_ref()
        pristine_now = self._current_pristine_ref()
        cur = self._history[self._history_index]
        cur_pristine = getattr(cur, "pristine_ref", None)
        if cur_pristine is None and cur.image_ref is not None:
            # 兼容旧历史步骤：没有单独保存最原始图像时按当前底图处理
            cur_pristine = cur.image_ref
        same_pristine = (
            (cur_pristine is None and pristine_now is None)
            or (
                cur_pristine is not None and pristine_now is not None
                and len(cur_pristine) == len(pristine_now)
                and all(a is b for a, b in zip(pristine_now, cur_pristine))
            )
        )
        same_images = cur.image_ref is not None and all(
            a is b for a, b in zip(image_ref, cur.image_ref)
        ) and same_pristine
        raw_now = self._current_raw_params()
        cur_raw = getattr(cur, "raw", None)
        hsl_now = self._current_hsl()
        cur_hsl = tuple(getattr(cur, "hsl", None) or ZERO_HSL)
        wb_now = self._wb_gains
        cur_wb = getattr(cur, "wb", None)
        effects_now = self._current_effects()
        cur_effects = tuple(getattr(cur, "effects", None) or DEFAULT_EFFECTS)
        extra_now = self._current_extra()
        cur_extra = getattr(cur, "extra", None)
        cur_masks = getattr(cur, "masks", None)
        if cur_masks is not None:
            masks_same = layers_equal(layers, cur_masks)
        else:
            masks_same = (
                not layers and self._masks_equal(mask, cur.mask) and local == cur.local
            )
        if not force and state == cur.state and local == cur.local and filt == cur.filter \
                and self._raw_equal(raw_now, cur_raw) \
                and hsl_now == cur_hsl and wb_now == cur_wb and effects_now == cur_effects \
                and extra_now == normalize_extra(cur_extra) \
                and masks_same and same_images:
            return
        self._history = self._history[: self._history_index + 1]
        self._history.append(
            HistoryStep(
                state, local, mask, label, image_ref, filt, raw_now,
                hsl_now, wb_now, effects_now, extra_now,
                step_masks, self._active_mask_index, pristine_now,
            )
        )
        self._history_index = len(self._history) - 1
        self._dirty = True
        self._update_history_actions()
        self._refresh_history_list()
        # 参数被改动后取消配方选中，否则再选同一个配方不会触发信号
        if not label.startswith("套用配方："):
            self._preset_choice.blockSignals(True)
            self._preset_choice.setCurrentIndex(0)
            self._preset_choice.blockSignals(False)
            self._delete_preset_button.setEnabled(False)
        self._trim_history()

    def _trim_history(self, limit=MAX_HISTORY_STEPS, max_bytes=MAX_HISTORY_BYTES):
        """把历史控制在 limit 步且总内存不超过 max_bytes，淘汰最早步骤释放内存。"""
        self._history, self._history_index, trimmed = trim_history(
            self._history, self._history_index, limit
        )
        self._history, self._history_index, memory_trimmed = trim_history_by_memory(
            self._history, self._history_index, max_bytes
        )
        if trimmed or memory_trimmed:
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
        pristine = getattr(step, "pristine_ref", None)
        if pristine is not None:
            self._pristine_ref = pristine
        elif step.image_ref is not None:
            self._pristine_ref = step.image_ref
        for (_name, key, _low, _high), value in zip(ADJUSTMENTS, step.state[:5]):
            slider = self._sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._labels[key].setText(str(value))
        self._update_temperature_label()
        self._histogram.set_tones(*step.state[5:])
        self._restore_hsl(getattr(step, "hsl", None))
        self._restore_wb_gains(getattr(step, "wb", None))
        self._restore_effects(getattr(step, "effects", None))
        self._restore_extra(getattr(step, "extra", None))
        self._restore_filter(getattr(step, "filter", None))
        # RAW 参数只恢复控件数值；图像本身由 image_ref 切回对应解码版本，无需重解码
        raw = getattr(step, "raw", None)
        if raw is not None:
            self._set_raw_controls(raw)
        # 恢复蒙版层（新历史带 masks 列表；旧历史只有单个 mask）
        step_masks = getattr(step, "masks", None)
        if step_masks is not None:
            self._mask_layers = clone_layers(step_masks)
            if self._mask_layers:
                active_idx = int(getattr(step, "active_mask", -1))
                self._active_mask_index = max(0, min(len(self._mask_layers) - 1, active_idx))
            else:
                self._active_mask_index = -1
            layer = self._active_mask_layer()
            self._canvas.set_mask(layer.mask if layer is not None else None)
            self._restore_local(layer.local if layer is not None else ZERO_LOCAL)
            self._refresh_mask_list()
        elif step.mask is not None:
            self._mask_layers = [MaskLayer(
                "蒙版 1", np.array(step.mask, dtype=np.float32), tuple(step.local)
            )]
            self._active_mask_index = 0
            self._mask_name_counter = max(self._mask_name_counter, 1)
            self._canvas.set_mask(self._mask_layers[0].mask)
            self._restore_local(self._mask_layers[0].local)
            self._refresh_mask_list()
        else:
            self._mask_layers = []
            self._active_mask_index = -1
            self._canvas.set_mask(None)
            self._restore_local(step.local)
            self._refresh_mask_list()
        self._dirty = self._history_index != 0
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

    def _on_tones_changed(self, *tones):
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
        layer = self._active_mask_layer()
        if layer is not None:
            layer.local = self._current_local()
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
        names = [a[0] for a in ADJUSTMENTS]
        parts = []
        for name, before, after in zip(names, old, new):
            text = _format_change_delta(name, before, after, prefix="局部")
            if text:
                parts.append(text)
        return "，".join(parts) if parts else "局部调整"

    def _restore_local(self, values):
        """把一组局部参数恢复到滑块（兼容旧历史里单个整数的写法）。"""
        if not isinstance(values, (tuple, list)):
            values = (values,) + (0,) * (len(ADJUSTMENTS) - 1)
        restored = []
        for (_name, key, _low, _high), value in zip(ADJUSTMENTS, values):
            slider = self._local_sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._local_labels[key].setText(str(slider.value()))
            restored.append(int(slider.value()))
        layer = self._active_mask_layer()
        if layer is not None:
            layer.local = tuple(restored)

    # ---------- HSL 分区调色 ----------

    def _current_hsl(self):
        """按 红/橙/黄/绿/青/蓝/紫/洋红 的顺序返回 24 个参数。"""
        return tuple(self._hsl_values)

    def _restore_hsl(self, values):
        """把 24 个 HSL 参数存好并刷新当前颜色的滑块（不触发渲染）。"""
        try:
            self._hsl_values = [
                int(v) for v in normalize_hsl_values(values).reshape(-1)
            ]
        except (TypeError, ValueError):
            self._hsl_values = list(ZERO_HSL)
        index = max(0, self._hsl_channel_combo.currentIndex())
        for j, part in enumerate(("h", "s", "l")):
            value = self._hsl_values[index * 3 + j]
            slider = self._hsl_sliders[part]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._hsl_labels[part].setText(str(value))

    def _on_hsl_channel_changed(self):
        # 切换颜色时只换滑块显示，参数本身没变，不需要记历史/重绘
        self._hsl_drag_start = None
        self._restore_hsl(self._current_hsl())

    def _on_hsl_pressed(self):
        self._hsl_drag_start = self._current_hsl()
        self._interacting = True

    def _on_hsl_changed(self, value):
        sender = self.sender()
        index = max(0, self._hsl_channel_combo.currentIndex())
        for j, (part, slider) in enumerate(self._hsl_sliders.items()):
            if sender is slider:
                self._hsl_labels[part].setText(str(value))
                self._hsl_values[index * 3 + j] = int(value)
                break
        if self._interacting:
            self._request_render()  # 拖动中：节流 + 低清
        else:
            self._render()          # 代码设值（撤销/配方）：直接高清

    def _on_hsl_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        current = self._current_hsl()
        if self._hsl_drag_start is not None and self._hsl_drag_start != current:
            self._snapshot(self._describe_hsl_change(self._hsl_drag_start, current))
        self._hsl_drag_start = None

    @staticmethod
    def _describe_hsl_change(old, new):
        part_names = {"h": "色相", "s": "饱和度", "l": "明亮度"}
        parts = []
        for i, (_key, label, _hue) in enumerate(HSL_CHANNELS):
            for j, part in enumerate(("h", "s", "l")):
                before, after = old[i * 3 + j], new[i * 3 + j]
                if before != after:
                    parts.append(f"{label}{part_names[part]} {after:+d}")
        if not parts:
            return "HSL 调整"
        shown = "，".join(parts[:6])
        return "HSL：" + shown + ("…" if len(parts) > 6 else "")

    def _reset_current_hsl(self):
        old = self._current_hsl()
        index = max(0, self._hsl_channel_combo.currentIndex())
        for j in range(3):
            self._hsl_values[index * 3 + j] = 0
        self._restore_hsl(self._current_hsl())
        self._hsl_drag_start = None
        self._interacting = False
        self._render_timer.stop()
        self._render()
        self._snapshot(self._describe_hsl_change(old, self._current_hsl()))

    def _reset_all_hsl(self):
        old = self._current_hsl()
        self._restore_hsl(ZERO_HSL)
        self._hsl_drag_start = None
        self._interacting = False
        self._render_timer.stop()
        self._render()
        self._snapshot(self._describe_hsl_change(old, ZERO_HSL))

    # ---------- 一键白平衡 ----------

    def _update_wb_label(self):
        self._wb_label.setText(
            "未启用" if self._wb_gains is None else describe_gains(self._wb_gains)
        )

    def _restore_wb_gains(self, gains):
        try:
            self._wb_gains = normalize_gains(gains)
        except (TypeError, ValueError):
            self._wb_gains = None
        self._update_wb_label()

    def _auto_white_balance(self):
        if self._original is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return
        try:
            gains = estimate_white_balance(self._original)
        except Exception as e:
            QMessageBox.warning(self, "自动白平衡失败", str(e))
            return
        self._wb_gains = gains
        self._update_wb_label()
        self._render()
        self._snapshot("一键白平衡：" + describe_gains(gains))
        self.statusBar().showMessage(
            f"已自动校正偏色：{describe_gains(gains)}（可 Ctrl+Z 撤销）"
        )

    def _clear_white_balance(self):
        if self._wb_gains is None:
            return
        self._wb_gains = None
        self._update_wb_label()
        self._render()
        self._snapshot("清除白平衡")
        self.statusBar().showMessage("已清除白平衡（可 Ctrl+Z 撤销）")

    # ---------- 多蒙版管理 ----------

    def _active_mask_layer(self):
        """当前选中的蒙版层；没有或下标失效返回 None。"""
        if 0 <= self._active_mask_index < len(self._mask_layers):
            return self._mask_layers[self._active_mask_index]
        return None

    def _next_mask_name(self):
        existing = {layer.name for layer in self._mask_layers}
        while True:
            self._mask_name_counter += 1
            name = f"蒙版 {self._mask_name_counter}"
            if name not in existing:
                return name

    def _new_mask_layer(self, mask=None, select=True, name=None):
        """追加一个蒙版层；select=True 时设为当前层并同步画布/局部滑块。"""
        if mask is not None:
            mask = np.array(mask, dtype=np.float32)
        layer = MaskLayer(name or self._next_mask_name(), mask, ZERO_LOCAL, True)
        self._mask_layers.append(layer)
        if select:
            self._active_mask_index = len(self._mask_layers) - 1
            self._canvas.set_mask(layer.mask)
            self._restore_local(layer.local)
        self._refresh_mask_list()
        return layer

    def _refresh_mask_list(self):
        """把蒙版列表控件与 _mask_layers 同步（不触发 itemChanged 递归）。"""
        widget = getattr(self, "_mask_list", None)
        if widget is None:
            return
        widget.blockSignals(True)
        widget.clear()
        for layer in self._mask_layers:
            item = QListWidgetItem(layer.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if layer.visible else Qt.Unchecked)
            widget.addItem(item)
        if 0 <= self._active_mask_index < len(self._mask_layers):
            widget.setCurrentRow(self._active_mask_index)
        else:
            widget.setCurrentRow(-1)
        widget.blockSignals(False)

    def _select_mask_layer(self, index):
        """切换当前编辑的蒙版层，把它的蒙版与局部参数载入画布/滑块。"""
        if not (0 <= index < len(self._mask_layers)):
            self._active_mask_index = -1
            self._canvas.set_mask(None)
            self._restore_local(ZERO_LOCAL)
            self._refresh_mask_list()
            return
        self._active_mask_index = index
        layer = self._mask_layers[index]
        self._canvas.set_mask(layer.mask)
        self._restore_local(layer.local)
        self._refresh_mask_list()

    def _clear_all_masks(self):
        """清空全部蒙版层（打开新图/重置/AI 消除后调用，不记历史）。"""
        self._mask_layers = []
        self._active_mask_index = -1
        self._canvas.set_mask(None)
        self._ai_points = []
        self._restore_local(ZERO_LOCAL)
        self._refresh_mask_list()

    def _sync_active_mask_from_canvas(self):
        """画布绘制/选区改动了当前蒙版数组后，写回当前蒙版层。"""
        layer = self._active_mask_layer()
        if layer is not None:
            layer.mask = self._canvas.mask()

    def _on_mask_row_changed(self, row):
        if row == self._active_mask_index or not (0 <= row < len(self._mask_layers)):
            return
        self._select_mask_layer(row)
        self._render()

    def _on_mask_item_changed(self, item):
        row = self._mask_list.row(item)
        if not (0 <= row < len(self._mask_layers)):
            return
        layer = self._mask_layers[row]
        visible = item.checkState() == Qt.Checked
        if layer.visible == visible:
            return
        layer.visible = visible
        self._render()
        action = "显示" if visible else "隐藏"
        self._snapshot(f"蒙版：{action} {layer.name}")

    def _on_new_mask_clicked(self):
        if self._original is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return
        w, h = self._original.size
        layer = self._new_mask_layer(np.zeros((h, w), dtype=np.float32), select=True)
        if not self._show_mask_button.isChecked():
            self._show_mask_button.setChecked(True)
        self._snapshot(f"新建蒙版：{layer.name}")
        self._render()
        self.statusBar().showMessage(
            f"已新建 {layer.name}：用画笔或渐变绘制，局部滑块只作用于它"
        )

    def _on_rename_mask_clicked(self):
        layer = self._active_mask_layer()
        if layer is None:
            return
        name, ok = QInputDialog.getText(
            self, "重命名蒙版", "蒙版名称：", text=layer.name
        )
        name = (name or "").strip()
        if not ok or not name or name == layer.name:
            return
        layer.name = name
        self._refresh_mask_list()
        self._snapshot(f"蒙版：重命名为 {name}")

    def _on_delete_mask_clicked(self):
        layer = self._active_mask_layer()
        if layer is None:
            return
        index = self._active_mask_index
        del self._mask_layers[index]
        if self._mask_layers:
            self._select_mask_layer(min(index, len(self._mask_layers) - 1))
        else:
            self._active_mask_index = -1
            self._canvas.set_mask(None)
            self._restore_local(ZERO_LOCAL)
            self._refresh_mask_list()
        self._ai_points = []
        self._snapshot(f"删除蒙版：{layer.name}")
        self._render()
        self.statusBar().showMessage(f"已删除 {layer.name}（可 Ctrl+Z 撤销）")

    def _on_mask_drag_started(self):
        self._interacting = True
        if self._active_mask_layer() is None:
            # 还没有蒙版（或上次删光了）：开始绘制时自动新建一层
            self._new_mask_layer(self._canvas.mask(), select=True)
        self._mask_drag_snapshot = clone_layers(self._mask_layers)

    def _on_mask_changed(self):
        self._sync_active_mask_from_canvas()
        self._request_render()

    def _on_mask_drag_finished(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        self._sync_active_mask_from_canvas()
        tool = self._current_tool_name()
        if not layers_equal(self._mask_drag_snapshot, self._mask_layers):
            self._snapshot(f"蒙版：{tool}")
        self._mask_drag_snapshot = None

    def _current_tool_name(self):
        for name, tool in TOOLS:
            btn = self._tool_buttons.get(tool)
            if btn is not None and btn.isChecked():
                return name
        return "画笔"

    def _on_tab_changed(self, index):
        """离开蒙版/裁剪/效果/修饰页时回到合适模式；进入修饰页自动启用仿制图章。"""
        previous = getattr(self, "_last_tab_index", index)
        self._last_tab_index = index
        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return
        clone_tab = getattr(self, "_clone_tab_index", -1)
        if previous == clone_tab and index != clone_tab:
            if canvas.tool() == PhotoCanvas.TOOL_CLONE:
                self._select_tool(PhotoCanvas.TOOL_ZOOM)
        mask_tab = getattr(self, "_mask_tab_index", -1)
        if previous == mask_tab and index != mask_tab:
            if canvas.tool() != PhotoCanvas.TOOL_ZOOM:
                self._select_tool(PhotoCanvas.TOOL_ZOOM)
        crop_tab = getattr(self, "_crop_tab_index", -1)
        if previous == crop_tab and index != crop_tab:
            if canvas.tool() == PhotoCanvas.TOOL_GUIDE:
                canvas.set_tool(PhotoCanvas.TOOL_ZOOM)
        effects_tab = getattr(self, "_effects_tab_index", -1)
        if previous == effects_tab and index != effects_tab:
            if canvas.tool() == PhotoCanvas.TOOL_FOCUS:
                self._leave_focus_pick()
        if index == clone_tab and index != previous:
            # 离开效果页时顺手关掉「查看深度图」，否则仿制会画在深度图上
            if getattr(self, "_lens_blur_show_depth", False):
                viz = getattr(self, "_blur_viz_check", None)
                if viz is not None:
                    viz.setChecked(False)
            self._select_tool(PhotoCanvas.TOOL_CLONE)
            if self._clone_source is None:
                self.statusBar().showMessage(
                    "仿制图章：按住 Alt 点击画面设置取样点，再在目标位置按住左键拖动涂抹"
                )

    def _sync_mask_mode_combo(self, tool):
        """让蒙版页的操作模式下拉框与当前工具保持一致。"""
        combo = getattr(self, "_mask_mode_combo", None)
        if combo is None:
            return
        if tool == PhotoCanvas.TOOL_AI:
            key = "ai"
        elif tool in MASK_PAINT_TOOLS:
            key = "mask"
        else:
            key = "mouse"
        idx = combo.findData(key)
        if idx >= 0 and combo.currentIndex() != idx:
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)

    def _on_mask_mode_changed(self, index):
        """蒙版页操作模式切换：蒙版 / AI 选区 / 鼠标。"""
        combo = self._mask_mode_combo
        key = combo.itemData(index) if 0 <= index < combo.count() else None
        if key == "ai":
            self._select_tool(PhotoCanvas.TOOL_AI)
        elif key == "mouse":
            self._select_tool(PhotoCanvas.TOOL_ZOOM)
        elif key == "mask":
            tool = getattr(self, "_last_mask_tool", PhotoCanvas.TOOL_BRUSH)
            if tool not in MASK_PAINT_TOOLS:
                tool = PhotoCanvas.TOOL_BRUSH
            self._select_tool(tool)

    def _on_zoom_changed(self, zoom):
        if zoom <= 1.001:
            self._zoom_label.setText("适应窗口")
            return
        try:
            canvas = self._canvas
            dpr = float(canvas.devicePixelRatioF() or 1.0)
            full = canvas._source_full_size
            src_w = full[0] if full else (canvas._image_size[0] if canvas._image_size else 0)
            disp_w = canvas._display_rect[2] if canvas._display_rect else 0
            pct = disp_w * dpr / max(1, src_w) * 100.0
            self._zoom_label.setText(f"{pct:.0f}%")
        except Exception:
            self._zoom_label.setText(f"放大 {zoom:.0%}")

    def _select_tool(self, tool):
        """统一切换画布工具：同步工具按钮与操作模式下拉框。"""
        if tool in MASK_PAINT_TOOLS:
            self._last_mask_tool = tool
        if tool in MASK_PAINT_TOOLS or tool == PhotoCanvas.TOOL_AI:
            self._last_edit_tool = tool
        self._canvas.set_tool(tool)
        for t, btn in getattr(self, "_tool_buttons", {}).items():
            btn.setChecked(t == tool)
        focus_btn = getattr(self, "_focus_pick_button", None)
        if focus_btn is not None and focus_btn.isChecked() and tool != PhotoCanvas.TOOL_FOCUS:
            focus_btn.blockSignals(True)
            focus_btn.setChecked(False)
            focus_btn.blockSignals(False)
        clone_btn = getattr(self, "_clone_tool_button", None)
        if clone_btn is not None:
            want_clone = tool == PhotoCanvas.TOOL_CLONE
            if clone_btn.isChecked() != want_clone:
                clone_btn.blockSignals(True)
                clone_btn.setChecked(want_clone)
                clone_btn.blockSignals(False)
        if tool == PhotoCanvas.TOOL_CLONE:
            self._sync_clone_brush()
        self._sync_mask_mode_combo(tool)
        # 选中任何蒙版工具或 AI 选区时自动打开蒙版预览，方便看到涂在哪里
        if (tool in MASK_PAINT_TOOLS or tool == PhotoCanvas.TOOL_AI) and \
                not self._show_mask_button.isChecked():
            self._show_mask_button.setChecked(True)

    def _clear_mask(self):
        """清空全部蒙版并记一步历史（兼容旧调用）。"""
        self._clear_all_masks()
        self._snapshot("清除蒙版")
        self._render()

    # ---------- AI 选区 ----------

    def _set_ai_mode(self, mode):
        """切换 AI 选区与当前蒙版的合成方式，同时切换画布的拖动方向。"""
        self._ai_mode = mode
        for m, btn in getattr(self, "_ai_mode_buttons", {}).items():
            btn.blockSignals(True)
            btn.setChecked(m == mode)
            btn.blockSignals(False)
        # 从蒙版减模式下，拖动默认擦除（等同橡皮）；其余模式拖动默认补画
        self._canvas.set_ai_drag_erase(mode == "subtract")
        # 切换模式后，上一次的点提示不再适用，下次点击重新开始
        self._ai_points = []
        hints = {
            "new": "新选区：点击新建一个蒙版；拖动补画，Shift+拖动擦除",
            "add": "蒙版叠加：逐个点击并入当前蒙版；拖动补画，Shift+拖动擦除",
            "subtract": "从蒙版减：点击挖掉选中区域；拖动即擦除（橡皮），Shift+拖动补画",
        }
        self.statusBar().showMessage(hints.get(mode, ""))

    def _apply_ai_mask_result(self, selected, mode):
        """按模式把 AI 选区写入蒙版层：新选区新建一层，其余并入当前层。"""
        selected = np.array(selected, dtype=np.float32)
        current_layer = self._active_mask_layer()
        if mode == "new" or current_layer is None:
            layer = self._new_mask_layer(selected, select=True)
            self._canvas.set_mask(layer.mask)
        else:
            combined = self._combine_ai_mask(current_layer.mask, selected, mode)
            current_layer.mask = np.array(combined, dtype=np.float32)
            self._canvas.set_mask(current_layer.mask)
        self._refresh_mask_list()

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
                "AI 选区缺少依赖。请双击项目根目录的「一键启用 AI.bat」自动安装，或在项目目录执行：\n"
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
            point_count = len(self._ai_points)
            if self._ai_mode in ("add", "subtract"):
                self._ai_points = []

            # SAM 用的是预览图，返回的蒙版尺寸正好和画布一致，无需缩放
            if (self._ai_mode == "new" and point_count > 1
                    and self._active_mask_layer() is not None):
                # 新选区模式下多次点击是在精修同一个物体，替换当前新层的蒙版
                layer = self._active_mask_layer()
                layer.mask = np.array(mask, dtype=np.float32)
                self._canvas.set_mask(layer.mask)
            else:
                self._apply_ai_mask_result(mask, self._ai_mode)
            self._render()
            mode_name = AI_MODE_NAMES[self._ai_mode]
            self._snapshot(
                f"AI {mode_name} · {point_count} 点 · 得分 {score:.2f}"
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
        """把 AI 蒙版按当前模式写入当前/新建蒙版层、渲染、记历史。"""
        self._apply_ai_mask_result(mask, self._ai_mode)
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
            mode_name = AI_MODE_NAMES[self._ai_mode]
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
            mode_name = AI_MODE_NAMES[self._ai_mode]
            self._apply_ai_result(mask, score, f"AI 选人物 · {mode_name}")
            self.statusBar().showMessage(f"{note}，已合成蒙版（得分 {score:.2f}）。可拖动微调。")
        except Exception as e:
            QMessageBox.warning(self, "一键选人物失败", str(e))
            self.statusBar().showMessage(f"一键选人物失败：{e}")
        finally:
            self._ai_busy = False

    # ---------- 镜头校正 ----------

    @staticmethod
    def _lens_label_text(profile):
        if profile is None:
            return "未启用镜头校正：可从下方内置镜头库选择，或导入 .lcp / lensfun .xml"
        lines = [f"已应用：{profile.get('name') or '镜头配置文件'}"]
        lines.append(lens_summary(profile))
        return "\n".join(lines)

    @staticmethod
    def _lens_tooltip(profile):
        if profile is None:
            return ("支持内置 lensfun 镜头库（按 EXIF 自动匹配）、Adobe Camera Raw 的 .lcp、"
                    "lensfun .xml，以及简单 JSON 镜头配置")
        meta = []
        if profile.get("lens"):
            meta.append(f"镜头：{profile['lens']}")
        if profile.get("camera"):
            meta.append(f"相机：{profile['camera']}")
        if profile.get("focal_length"):
            meta.append(f"焦距：{profile['focal_length']:g} mm")
        if profile.get("crop_factor"):
            meta.append(f"裁切系数：{profile['crop_factor']:g}")
        return "\n".join(meta) or "镜头配置文件"

    def _current_lens_strengths(self):
        sliders = getattr(self, "_lens_sliders", None)
        if not sliders:
            return (100, 100)
        return (
            int(sliders["distortion"].value()),
            int(sliders["vignette"].value()),
        )

    def _apply_lens_controls(self, profile):
        """把镜头配置与强度写回控件（不触发渲染/信号）。"""
        sliders = getattr(self, "_lens_sliders", None)
        if not sliders:
            return
        if profile is not None:
            values = (
                int(profile.get("distortion_strength", 100)),
                int(profile.get("vignette_strength", 100)),
            )
        else:
            values = (100, 100)
        for key, value in zip(("distortion", "vignette"), values):
            slider = sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            slider.setEnabled(profile is not None)
            self._lens_labels[key].setText(f"{value}%")
        self._clear_lens_button.setEnabled(profile is not None)
        self._lens_name_label.setText(self._lens_label_text(profile))
        self._lens_name_label.setToolTip(self._lens_tooltip(profile))
        self._lens_last_values = values
        combo = getattr(self, "_lens_combo", None)
        if combo is not None:
            text = ""
            if profile is not None:
                try:
                    from engine.lens_db import is_builtin_name
                    if is_builtin_name(profile.get("name") or ""):
                        text = profile["name"]
                except Exception:
                    text = ""
            combo.blockSignals(True)
            combo.setEditText(text)
            combo.blockSignals(False)

    def _auto_match_lens_profile(self, path):
        """按图片/RAW 的 EXIF 镜头、焦距与光圈在内置镜头库里找配置；没有返回 None。"""
        hint_lens, hint_focal, hint_aperture = (None, 0.0, 0.0)
        try:
            hint_lens, hint_focal, hint_aperture = exif_lens_info(path)
        except Exception:
            log.exception("读取 EXIF 镜头信息失败：%s", path)
        self._lens_hint = (hint_lens, hint_focal, hint_aperture)
        if not hint_lens:
            return None
        try:
            from engine.lens_db import find_builtin_profile
            return find_builtin_profile(hint_lens, hint_focal, hint_aperture)
        except Exception:
            log.exception("自动匹配内置镜头失败：%s", path)
            return None

    def _on_lens_combo_activated(self, index):
        name = self._lens_combo.itemText(index) if index >= 0 else ""
        self._apply_builtin_lens(name)

    def _on_lens_combo_text(self):
        self._apply_builtin_lens(self._lens_combo.currentText())

    def _apply_builtin_lens(self, name):
        """从内置镜头库按显示名套用镜头校正（手动选择时调用）。"""
        name = str(name or "").strip()
        if not name:
            return
        try:
            from engine.lens_db import profile_for_name
        except Exception:
            log.exception("加载内置镜头库失败")
            return
        hint = tuple(getattr(self, "_lens_hint", (None, 0.0, 0.0)) or (None, 0.0, 0.0))
        focal = float(hint[1] or 0.0) if len(hint) > 1 else 0.0
        aperture = float(hint[2] or 0.0) if len(hint) > 2 else 0.0
        profile = profile_for_name(name, focal, aperture)
        if profile is None:
            self.statusBar().showMessage(f"内置镜头库里没有这支镜头或缺少标定数据：{name}")
            return
        self._lens_profile = profile
        self._apply_lens_controls(profile)
        self._render()
        self._snapshot(f"镜头校正：{profile['name']}")
        self.statusBar().showMessage(
            f"已应用内置镜头校正：{profile['name']}（{lens_summary(profile)}）"
        )

    def _on_import_lens(self):
        from .settings import get_last_dir, set_last_dir
        path, _ = QFileDialog.getOpenFileName(
            self, "导入镜头配置文件", get_last_dir(),
            "镜头配置文件 (*.lcp *.xml *.json);;所有文件 (*)",
        )
        if not path:
            return
        # 当前图片的 EXIF 镜头/焦距/光圈：用于在 lensfun 数据库文件里自动选中对应镜头与标定档
        hint_lens, hint_focal, hint_aperture = (None, 0.0, 0.0)
        if getattr(self, "_source_path", None):
            try:
                hint_lens, hint_focal, hint_aperture = exif_lens_info(self._source_path)
            except Exception:
                hint_lens, hint_focal, hint_aperture = (None, 0.0, 0.0)
        try:
            try:
                profile = parse_profile(path, focal=hint_focal, aperture=hint_aperture)
            except LensSelectionRequired as need:
                profile = None
                if hint_lens:
                    try:
                        profile = parse_profile(
                            path, lens_name=hint_lens, focal=hint_focal, aperture=hint_aperture
                        )
                    except LensSelectionRequired:
                        profile = None
                if profile is None:
                    names = need.names
                    default_index = 0
                    if hint_lens:
                        key = hint_lens.lower()
                        for i, candidate in enumerate(names):
                            low = candidate.lower()
                            if key and (key in low or low in key):
                                default_index = i
                                break
                    chosen, ok = QInputDialog.getItem(
                        self,
                        "选择镜头",
                        f"该文件包含 {len(names)} 支镜头，请选择要导入的一支：",
                        names,
                        default_index,
                        False,
                    )
                    if not ok or not chosen:
                        return
                    profile = parse_profile(
                        path, lens_name=chosen, focal=hint_focal, aperture=hint_aperture
                    )
        except Exception as e:
            log.exception("导入镜头配置文件失败：%s", path)
            QMessageBox.warning(self, "导入失败", f"无法解析镜头配置文件：\n{e}")
            return
        self._lens_profile = profile
        set_last_dir(os.path.dirname(os.path.abspath(path)))
        self._apply_lens_controls(profile)
        self._render()
        self._snapshot(f"导入镜头校正：{profile['name']}")
        self.statusBar().showMessage(
            f"已导入镜头配置文件：{profile['name']}（{lens_summary(profile)}）"
        )

    def _on_clear_lens(self):
        if self._lens_profile is None:
            return
        self._lens_profile = None
        self._apply_lens_controls(None)
        self._render()
        self._snapshot("清除镜头校正")
        self.statusBar().showMessage("已清除镜头校正")

    @staticmethod
    def _describe_lens_strength_change(old, new):
        old = tuple(old or (100, 100))
        new = tuple(new or (100, 100))
        parts = []
        for name, before, after in zip(("畸变校正", "暗角校正"), old, new):
            if before != after:
                parts.append(f"{name} {after - before:+d}%")
        return "，".join(parts)

    def _on_lens_pressed(self):
        self._lens_drag_start = self._current_lens_strengths()
        self._interacting = True

    def _on_lens_slider_changed(self, value, key):
        labels = getattr(self, "_lens_labels", {})
        if key in labels:
            labels[key].setText(f"{value}%")
        if self._lens_profile is None:
            return
        if self._interacting:
            self._request_render()
            return
        old = tuple(getattr(self, "_lens_last_values", self._current_lens_strengths()))
        new = self._current_lens_strengths()
        self._lens_last_values = new
        self._render()
        label = self._describe_lens_strength_change(old, new)
        if label:
            self._snapshot(label)

    def _on_lens_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        new = self._current_lens_strengths()
        old = getattr(self, "_lens_drag_start", None) or new
        self._lens_drag_start = None
        self._lens_last_values = new
        label = self._describe_lens_strength_change(old, new)
        if label:
            self._snapshot(label)

    # ---------- 效果（暗角 / 颗粒） ----------

    def _current_effects(self):
        """按 暗角(强度/范围/柔和度) + 颗粒(强度/大小/色彩程度) 的顺序返回。"""
        return tuple(
            self._vignette_sliders[k].value() for k in ("strength", "radius", "softness")
        ) + tuple(
            self._grain_sliders[k].value() for k in ("strength", "size", "colorize")
        )

    @staticmethod
    def _describe_effect_change(old, new):
        old = tuple(old or DEFAULT_EFFECTS)
        new = tuple(new or DEFAULT_EFFECTS)
        parts = []
        for name, before, after in zip(EFFECT_NAMES, old, new):
            if before != after:
                unit = "" if name == "颗粒大小" else "%"
                parts.append(f"{name} {after - before:+d}{unit}")
        return "，".join(parts)

    def _restore_effects(self, values):
        """把六项效果写回滑块，不触发渲染（撤销/配方/重置用）。"""
        numbers = list(DEFAULT_EFFECTS)
        if isinstance(values, (list, tuple)) and len(values) == len(DEFAULT_EFFECTS):
            try:
                numbers = [int(v) for v in values]
            except (TypeError, ValueError):
                numbers = list(DEFAULT_EFFECTS)
        sliders = (
            [self._vignette_sliders[k] for k in ("strength", "radius", "softness")]
            + [self._grain_sliders[k] for k in ("strength", "size", "colorize")]
        )
        labels = (
            [self._vignette_labels[k] for k in ("strength", "radius", "softness")]
            + [self._grain_labels[k] for k in ("strength", "size", "colorize")]
        )
        for slider, label, value in zip(sliders, labels, numbers):
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            label.setText(str(slider.value()))
        self._effect_last_values = self._current_effects()

    def _on_effect_pressed(self):
        self._effect_drag_start = self._current_effects()
        self._interacting = True

    def _on_effect_changed(self, value, group, key):
        labels = self._vignette_labels if group == "v" else self._grain_labels
        labels[key].setText(str(value))
        if self._interacting:
            self._request_render()
            return
        # 键盘方向键没有 pressed/released，直接记这一步的增量
        old = self._effect_last_values
        new = self._current_effects()
        self._effect_last_values = new
        self._render()
        label = self._describe_effect_change(old, new)
        if label:
            self._snapshot(label)

    def _on_effect_released(self, _group):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        old = self._effect_drag_start
        self._effect_drag_start = None
        new = self._current_effects()
        self._effect_last_values = new
        label = self._describe_effect_change(old, new)
        if label:
            self._snapshot(label)

    def _reset_effect_group(self, group):
        old = self._current_effects()
        if group == "v":
            keys = ("strength", "radius", "softness")
            sliders, labels, defaults = (
                self._vignette_sliders, self._vignette_labels, DEFAULT_EFFECTS[:3]
            )
        else:
            keys = ("strength", "size", "colorize")
            sliders, labels, defaults = (
                self._grain_sliders, self._grain_labels, DEFAULT_EFFECTS[3:]
            )
        for key, default in zip(keys, defaults):
            slider = sliders[key]
            slider.blockSignals(True)
            slider.setValue(default)
            slider.blockSignals(False)
            labels[key].setText(str(slider.value()))
        self._render()
        self._effect_last_values = self._current_effects()
        label = self._describe_effect_change(old, self._current_effects())
        self._snapshot(label or ("暗角归零" if group == "v" else "颗粒归零"))

    def _reset_vignette(self):
        self._reset_effect_group("v")

    def _reset_grain(self):
        self._reset_effect_group("g")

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
        self._reset_upright_state()  # 裁剪后原图坐标变化，透视参数/引导线重置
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
            # 最原始图像按同样的框裁剪，保持与当前底图尺寸一致
            pristine = self._pristine_ref
            self._pristine_ref = None
            if (pristine is not None and len(pristine) >= 2
                    and pristine[0] is not None and pristine[1] is not None
                    and pristine[1].size == self._original.size):
                p_preview, p_full = pristine[1], pristine[0]
                p_pw, p_ph = p_preview.size
                p_fw, p_fh = p_full.size
                p_full_box = (
                    int(box[0] * p_fw / p_pw), int(box[1] * p_fh / p_ph),
                    int(box[2] * p_fw / p_pw), int(box[3] * p_fh / p_ph),
                )
                new_p_full = apply_crop(p_full, p_full_box)
                new_p_preview = apply_crop(p_preview, box)
                self._pristine_ref = (
                    new_p_full, new_p_preview,
                    make_preview(new_p_full, max_edge=700),
                )
            # 所有蒙版层同步裁剪
            if self._mask_layers:
                for layer in self._mask_layers:
                    if layer.mask is not None:
                        layer.mask = crop_mask(layer.mask, box)
                active = self._active_mask_layer()
                self._canvas.set_mask(active.mask if active is not None else None)
                self._refresh_mask_list()
            else:
                self._canvas.set_mask(crop_mask(self._canvas.mask(), box))

            self._original_full = new_full
            self._original = new_preview
            self._original_fast = new_fast
            self._ai_points = []  # 裁剪后旧点坐标失效
            self._invalidate_depth_state()  # 裁剪改变构图，景深与焦点需重算
            self._reset_clone_state()  # 裁剪改变构图，旧取样点坐标失效
        except Exception as e:
            QMessageBox.warning(self, "裁剪失败", f"无法完成裁剪：\n{e}")
            return

        # 退出裁剪模式，记一步历史（含新图像引用）
        self._crop_button.setChecked(False)
        self._canvas.stop_crop()
        self._view_reset_pending = True  # 裁剪改变画面尺寸，回到适应窗口
        self._snapshot(f"裁剪 → {new_full.width}×{new_full.height}", force=True)
        self._render()
        self.statusBar().showMessage(
            f"已裁剪：{new_full.width} × {new_full.height} 像素（可 Ctrl+Z 撤销）"
        )

    # ---------- 文件与渲染 ----------

    def _open_image(self, checked=False, start_dir: str | None = None):
        """打开文件选择框并载入图片。

        QAction.triggered 会把 checked(bool) 作为第一个参数传进来，
        这里要忽略它，否则会被当成目录传给 QFileDialog 导致 TypeError。
        """
        if isinstance(checked, str) and start_dir is None:
            # 兼容旧调用：_open_image("某个目录")
            start_dir = checked
        if not isinstance(start_dir, str) or not start_dir:
            start_dir = get_last_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "打开照片", start_dir, OPEN_FILE_FILTER,
        )
        if not path:
            return
        self._load_image_path(path)

    def _load_image_path(self, path: str) -> bool:
        """按路径打开普通图片或 RAW，成功返回 True，并记录最近文件/上次目录。"""
        path = os.path.abspath(path)
        try:
            from engine.raw import is_raw
            self._source_path = path
            if is_raw(path):
                self._raw_path = None
                self._raw_params = None
                self._raw_info = None
                self._raw_action.setEnabled(False)
                self._raw_group.setVisible(False)
                if not self._open_raw(path):
                    return False  # RAW 解码失败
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
            log.exception("打开图片失败：%s", path)
            QMessageBox.warning(self, "打开失败", f"无法打开这张图片：\n{e}")
            return False

        # 大图用预览图编辑，避免每次调整都在全分辨率上运算导致卡顿/闪退
        self._original = make_preview(self._original_full)
        # 拖动时用的低清版：长边 700，渲染快约 4 倍，松手后恢复高清
        self._original_fast = make_preview(self._original_full, max_edge=700)
        # 记住这次打开的最原始图像，供「按住看原图」/对比滑杆使用
        self._pristine_ref = self._current_image_ref()
        self._interacting = False
        self._invalidate_depth_state()
        self._reset_clone_state()
        is_preview = needs_preview(self._original_full)

        self._reset_sliders()
        self._local_drag_start = None
        self._hsl_drag_start = None
        self._clear_all_masks()
        self._mask_name_counter = 0
        self._ai_image_id = None
        # 开箱即用的镜头校正：按 EXIF 镜头型号与焦距自动匹配内置 lensfun 镜头库
        auto_lens = self._auto_match_lens_profile(path)
        self._lens_profile = auto_lens
        self._apply_lens_controls(auto_lens)
        self._history = [HistoryStep(
            ZERO_STATE, ZERO_LOCAL, None, "原始状态",
            self._current_image_ref(), None, self._current_raw_params(),
            ZERO_HSL, None, None, self._current_extra(), [], -1,
            self._pristine_ref,
        )]
        self._history_index = 0
        self._dirty = False
        self._view_reset_pending = True  # 打开新图回到适应窗口
        self._update_history_actions()
        self._refresh_history_list()
        self._render()
        if self._preview_should_async():
            # 后台高清预览算好前先立即显示底图，避免还停留在上一张照片
            self._current = self._original
            self._canvas.set_source_full_size(self._original_full.size)
            self._canvas.set_image(self._original, preserve_view=False)
        self._refresh_ai_controls()
        fw, fh = self._original_full.size
        pw, ph = self._original.size
        self.setWindowTitle(f"AuroraMate - {os.path.basename(path)}")
        source = f"RAW（{self._raw_info}）" if getattr(self, "_raw_info", None) else "已打开"
        lens_note = (
            f"；已按内置镜头库自动校正：{auto_lens['name']}（可在「效果」页调整或清除）"
            if auto_lens is not None else ""
        )
        if is_preview:
            self.statusBar().showMessage(
                f"{source}：{fw} × {fh} 像素（编辑预览 {pw} × {ph}，保存时按原尺寸输出）{lens_note}"
            )
        else:
            self.statusBar().showMessage(f"{source}：{fw} × {fh} 像素{lens_note}")
        set_last_dir(path)
        add_recent_file(path)
        self._refresh_recent_menu()
        return True

    def _reset_sliders(self):
        for slider in self._sliders.values():
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        for label in self._labels.values():
            label.setText("0")
        self._update_temperature_label()
        self._histogram.set_tones(0, 0, 0, 0, 0)
        self._restore_local(ZERO_LOCAL)
        self._restore_hsl(ZERO_HSL)
        self._restore_wb_gains(None)
        self._restore_effects(DEFAULT_EFFECTS)
        self._restore_extra(DEFAULT_EXTRA)
        self._restore_filter(None)

    def _reset(self):
        # 归零所有调整：全局五项 + 色调 + HSL + 白平衡 + 局部 + 滤镜 + 效果 + 蒙版 + RAW
        self._reset_sliders()
        self._local_drag_start = None
        self._hsl_drag_start = None
        self._clear_all_masks()
        self._mask_name_counter = 0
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
        original = self._pristine_preview() or self._original
        self._comparing = True
        self._invalidate_detail()
        self._canvas.set_image(original, preserve_view=True)
        self._histogram.set_image(original)
        self.statusBar().showMessage("正在查看最原始的原图（松开按钮恢复）")

    def _show_adjusted(self):
        if self._original is None:
            return
        self._comparing = False
        self._render()
        self.statusBar().showMessage("已恢复调整后效果")

    def _on_split_toggled(self, checked):
        """开关前后对比滑杆。两种对比方式互斥，避免画面来源打架。"""
        self._compare_button.setEnabled(not checked)
        if checked:
            compare_image = self._pristine_preview() or self._original
            self._canvas.set_split_enabled(False)
            self._canvas.set_compare_image(compare_image)
            self._canvas.set_split_enabled(True)
            self._split_compare_ref = compare_image
            self.statusBar().showMessage("拖动画面中间的竖线：左侧最原始的原图，右侧调整后")
        else:
            self._canvas.set_split_enabled(False)
            self._canvas.set_compare_image(None)
            self._split_compare_ref = None
            self.statusBar().showMessage("已关闭对比滑杆")

    def _on_adjust(self, value):
        sender = self.sender()
        for _name, key, _low, _high in ADJUSTMENTS:
            if sender is self._sliders[key]:
                self._labels[key].setText(str(value))
                break
        self._update_temperature_label()
        if self._interacting:
            self._request_render()  # 拖动中：节流 + 低清
        else:
            self._render()          # 代码设值（重置/撤销）：直接高清

    def _current_render_params(self):
        """收集当前全部调整参数的纯数据快照，供纯函数管线/后台线程使用。"""
        state = self._current_state()
        return {
            "adjust": list(state[:5]),
            "tones": list(state[5:]),
            "local": list(self._current_local()),
            "filter": self._current_filter(),
            "hsl": list(self._current_hsl()),
            "wb_gains": None if self._wb_gains is None else list(self._wb_gains),
            "effects": list(self._current_effects()),
            "extra": self._current_extra(),
        }

    @staticmethod
    def _resize_mask(mask, size):
        """把蒙版数组缩放到给定 (宽, 高)；尺寸相同直接返回原数组。"""
        if mask is None:
            return None
        w, h = int(size[0]), int(size[1])
        if mask.shape == (h, w):
            return mask
        from PIL import Image as PILImage
        mask_img = PILImage.fromarray(
            (np.clip(mask, 0, 1) * 255).astype(np.uint8), "L"
        ).resize((w, h), PILImage.BILINEAR)
        return np.asarray(mask_img).astype(np.float32) / 255.0

    def _active_mask_array(self):
        """当前蒙版层的数组；没有层时兼容直接写在画布上的单蒙版。"""
        layer = self._active_mask_layer()
        if layer is not None:
            return layer.mask
        if not self._mask_layers:
            return self._canvas.mask()
        return None

    def _collect_mask_layers(self, size=None, only_adjusted=True):
        """收集要参与渲染/导出的 [(蒙版数组, 局部参数), ...]，必要时缩放到 size。"""
        entries = []
        if not self._mask_layers:
            canvas_mask = self._canvas.mask()
            local = self._current_local()
            if canvas_mask is not None and (not only_adjusted or any(local)):
                m = self._resize_mask(canvas_mask, size) if size else canvas_mask
                entries.append((m, tuple(local)))
            return entries
        for layer in self._mask_layers:
            if not layer.visible or layer.mask is None:
                continue
            if only_adjusted and not any(int(v) for v in layer.local):
                continue
            m = self._resize_mask(layer.mask, size) if size else layer.mask
            entries.append((m, tuple(int(v) for v in layer.local)))
        return entries

    def _full_mask_layers_for(self, base):
        """把全部可见蒙版的数组放大到全分辨率图尺寸，供单张导出/超分共用。"""
        return self._collect_mask_layers(base.size)

    @staticmethod
    def _geometry_signature(params):
        """几何参数（镜头校正 + Upright）的稳定签名，用于缓存失效判断。"""
        extra = normalize_extra((params or {}).get("extra"))
        return repr((extra.get("lens"), extra.get("upright")))

    def _geometry_base(self, base, params):
        """返回对 base 做过镜头校正 + Upright 后的图（按底图和几何参数缓存）。

        这两步只与底图和几何参数有关；调整曝光/颜色等滑块时底图不变，
        可以直接复用上次结果，省掉上百毫秒的重复重采样。
        """
        sig = self._geometry_signature(params)
        for ref, ref_sig, result in self._geo_cache:
            if ref is base and ref_sig == sig:
                return result
        result = apply_geometry(base, params)
        # 只保留最近两张底图（高清 / 拖动低清）的缓存，避免长期占内存
        self._geo_cache = [
            item for item in self._geo_cache if item[0] is not base
        ] + [(base, sig, result)]
        self._geo_cache = self._geo_cache[-2:]
        return result

    def _apply_adjustments(self, base, mask=None, mask_layers=None, preview=False):
        """把当前的调整参数应用到给定图像，返回调整后的图。

        base 可以是预览图，也可以是全分辨率原图——预览和保存共用同一套参数。
        mask 需与 base 尺寸一致；mask_layers 为多蒙版层的 [(数组, 局部参数)]。
        preview=True 表示界面预览：镜头模糊使用后台算好的景深图，还没算好时本次
        先跳过模糊并请求后台估算，完成后自动重绘；导出时复用同一张景深图，没有
        缓存则由管线对最终画面现场估算。预览时镜头校正/Upright 走几何缓存。
        """
        params = self._current_render_params()
        if preview and has_geometry(params):
            base = self._geometry_base(base, params)
            params = strip_geometry(params)
        extra = params.get("extra") or {}
        depth = None
        if extra.get("lens_blur"):
            depth = self._preview_depth_map()
            if depth is None:
                if preview:
                    self._request_depth_async()
                    extra_copy = dict(extra)
                    extra_copy["lens_blur"] = None
                    params = dict(params)
                    params["extra"] = extra_copy
        elif preview and getattr(self, "_lens_blur_show_depth", False):
            depth = self._preview_depth_map()
            if depth is None:
                self._request_depth_async()
        filt = params.get("filter")
        lut = self._get_lut(filt[0]) if filt else None
        return apply_pipeline(
            base, params, lut=lut, mask=mask, mask_layers=mask_layers, depth=depth
        )

    def _request_render(self):
        """拖动中请求重绘：用定时器合并连续请求，避免每格都渲染。"""
        self._render_timer.start(40)  # 40ms 内只渲染一次

    def _preview_should_async(self):
        """大图预览走后台线程；小图（以及多数单元测试）保持同步，行为不变。"""
        return bool(
            getattr(self, "_async_preview_enabled", True)
            and self._original_full is not None
            and needs_preview(self._original_full)
        )

    def _render(self):
        """在预览图上应用调整并显示。大图走后台渲染，小图同步渲染。"""
        if self._original is None:
            return
        # 参数/底图变了：先撤掉旧的高清细节层，等新预览出来后再按视口重画
        self._invalidate_detail()
        if self._preview_should_async():
            self._schedule_preview_render()
        else:
            self._render_now()

    def _drag_base(self):
        """拖动中默认用低清图保证流畅；放大检视时仍用高清预览，避免画面忽大忽小。"""
        if self._interacting and self._canvas.zoom() <= 1.001:
            return self._original_fast or self._original
        return self._original

    def _render_now(self):
        """同步渲染一遍预览（小图 / 拖动低清 / 导出前的界面路径）。"""
        # 拖动时用低清图（快 4 倍），松手/静态时用高清预览
        base = self._drag_base()
        if base is None:
            base = self._original
        # 多蒙版：每层按自己的局部参数混合，低清图时按比例缩放各层蒙版
        mask_layers = self._collect_mask_layers(base.size)
        current = self._apply_adjustments(base, mask_layers=mask_layers, preview=True)
        self._finish_render(current)

    def _prepare_preview_request(self, base):
        """在主线程收集一次后台预览渲染所需的纯数据快照。"""
        mask_layers = self._collect_mask_layers(base.size)
        params = self._current_render_params()
        extra = params.get("extra") or {}
        depth = None
        if extra.get("lens_blur"):
            depth = self._preview_depth_map()
            if depth is None:
                self._request_depth_async()
                extra_copy = dict(extra)
                extra_copy["lens_blur"] = None
                params = dict(params)
                params["extra"] = extra_copy
        elif getattr(self, "_lens_blur_show_depth", False):
            depth = self._preview_depth_map()
            if depth is None:
                self._request_depth_async()
        if has_geometry(params):
            base = self._geometry_base(base, params)
            params = strip_geometry(params)
        filt = params.get("filter")
        lut = self._get_lut(filt[0]) if filt else None
        return base, params, lut, mask_layers, depth

    def _schedule_preview_render(self):
        """请求一次后台预览渲染；渲染中再次请求只保留最新的一份。"""
        base = self._drag_base()
        if base is None:
            base = self._original
        prepared = self._prepare_preview_request(base)
        self._preview_pending = prepared
        if self._preview_worker is None:
            self._start_next_preview_render()

    def _start_next_preview_render(self):
        request = self._preview_pending
        self._preview_pending = None
        if request is None:
            return
        base, params, lut, mask_layers, depth = request
        self._preview_seq += 1
        seq = self._preview_seq
        worker = PreviewRenderWorker(
            seq, base, params, lut=lut, mask_layers=mask_layers,
            depth=depth, parent=self,
        )
        worker.rendered.connect(self._on_preview_rendered)
        worker.failed.connect(self._on_preview_failed)
        worker.finished.connect(self._on_preview_worker_finished)
        self._preview_worker = worker
        worker.start()

    def _on_preview_rendered(self, seq, image):
        if self._original is None:
            return
        # 仿制图章拖动中：先别用后台结果覆盖实时预览，松手后会重新渲染
        if getattr(self, "_clone_stroke_active", False):
            return
        # 有更新的请求排队时丢弃过期结果，避免画面来回跳
        if seq != self._preview_seq or self._preview_pending is not None:
            return
        if getattr(self, "_comparing", False):
            self._current = image
            return
        self._finish_render(image)

    def _on_preview_failed(self, seq, message):
        log.warning("预览渲染失败：%s", message)

    def _on_preview_worker_finished(self):
        worker = self._preview_worker
        self._preview_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._preview_pending is not None:
            self._start_next_preview_render()

    def _finish_render(self, current):
        """把渲染好的当前图更新到界面（同步/后台渲染共用）。"""
        self._current = current
        self._sync_curve_histogram()
        # 镜头模糊的「查看深度图」：画布显示景深灰度图（仅预览，不影响导出）
        display = self._current
        if getattr(self, "_lens_blur_show_depth", False):
            depth_image = self._depth_visual_image()
            if depth_image is not None:
                display = depth_image
        self._update_lens_blur_status()
        # 换图/裁剪/旋转等改变最原始图像引用时，对比滑杆左侧也要跟着换
        compare_image = self._pristine_preview() or self._original
        if self._split_button.isChecked() and self._split_compare_ref is not compare_image:
            self._canvas.set_compare_image(compare_image)
            self._split_compare_ref = compare_image
        if self._original_full is not None:
            self._canvas.set_source_full_size(self._original_full.size)
        if not self._comparing:
            preserve = not getattr(self, "_view_reset_pending", False)
            self._view_reset_pending = False
            self._canvas.set_image(display, preserve_view=preserve)
            self._histogram.set_image(self._current)
            self._update_upright_overlay()
        self._on_canvas_view_changed()

    # ---------- 放大检视：按视口渲染全分辨率细节 ----------

    def _preview_idle(self):
        return self._preview_worker is None and self._preview_pending is None

    def _detail_conditions_ok(self):
        if not getattr(self, "_detail_enabled", True):
            return False
        if self._original is None or self._original_full is None:
            return False
        if not needs_preview(self._original_full):
            return False
        if self._interacting or self._comparing:
            return False
        if getattr(self, "_clone_stroke_active", False):
            return False
        if getattr(self, "_lens_blur_show_depth", False):
            return False
        extra = self._current_extra() or {}
        if extra.get("lens_blur") is not None:
            return False
        if self._canvas._pixmap is None or self._canvas._display_rect is None:
            return False
        return True

    def _invalidate_detail(self):
        """清除高清细节层并作废正在渲染/排队的细节请求。"""
        timer = getattr(self, "_detail_timer", None)
        if timer is not None:
            timer.stop()
        self._detail_pending = None
        self._detail_last_key = None
        self._detail_seq = int(getattr(self, "_detail_seq", 0)) + 1
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            canvas.clear_detail_image()

    def _on_canvas_view_changed(self):
        if not getattr(self, "_detail_enabled", True):
            return
        canvas = getattr(self, "_canvas", None)
        if canvas is None or self._original is None:
            return
        if canvas.zoom() <= 1.001:
            self._invalidate_detail()
            return
        self._detail_timer.start(160)

    @staticmethod
    def _detail_signature(params, layers, lens, upright):
        return repr((
            params, lens, upright,
            [(id(mask), tuple(local or ())) for mask, local in (layers or ())],
        ))

    def _request_detail_render(self):
        """缩放/平移/调参停止后：为当前视口渲染一块原图分辨率的细节图。"""
        if not self._detail_conditions_ok():
            self._invalidate_detail()
            return
        if not self._preview_idle():
            self._detail_timer.start(120)
            return
        canvas = self._canvas
        if canvas._image_size is None or canvas._display_rect is None:
            self._invalidate_detail()
            return
        pw, ph = canvas._image_size
        if pw <= 0 or ph <= 0:
            self._invalidate_detail()
            return
        full_w, full_h = self._original_full.size
        dpr = float(canvas.devicePixelRatioF() or 1.0)
        dw = canvas._display_rect[2]
        # 屏幕每个预览像素占多少设备像素；换算成每个原图像素对应的设备像素
        view_scale = (dw * dpr) / float(pw)
        full_scale_x = full_w / float(pw)
        device_per_full = view_scale / max(full_scale_x, 1e-6)
        if view_scale <= 1.25 or device_per_full <= 0.05:
            # 还没放大到预览不够用的程度，不必渲染细节
            self._invalidate_detail()
            return
        # 细节渲染分辨率：不超过原图分辨率，略高于屏幕需求（1.25 倍超采样更清晰）
        scale = min(1.0, device_per_full * 1.25)
        rect = canvas.visible_image_rect(margin=0.0)
        if rect is None:
            self._invalidate_detail()
            return
        sx = full_w / float(pw)
        sy = full_h / float(ph)
        vx0 = max(0, int(math.floor(rect[0] * sx)))
        vy0 = max(0, int(math.floor(rect[1] * sy)))
        vx1 = min(full_w, max(vx0 + 1, int(math.ceil(rect[2] * sx))))
        vy1 = min(full_h, max(vy0 + 1, int(math.ceil(rect[3] * sy))))
        # 四周外扩：既减少小幅平移的重复渲染，也给清晰度/锐化等空间滤波留够邻域；
        # 放大到像素级时可见区域很小，仍保证至少 64 像素的搜索边距，像素颜色才准确
        pad_x = max(64, int(round((vx1 - vx0) * 0.2)))
        pad_y = max(64, int(round((vy1 - vy0) * 0.2)))
        fx0 = max(0, vx0 - pad_x)
        fy0 = max(0, vy0 - pad_y)
        fx1 = min(full_w, vx1 + pad_x)
        fy1 = min(full_h, vy1 + pad_y)
        if fx1 <= fx0 or fy1 <= fy0:
            self._invalidate_detail()
            return
        box = (fx0, fy0, fx1, fy1)

        params = self._current_render_params()
        extra = params.get("extra") or {}
        lens = extra.get("lens")
        upright = extra.get("upright")
        layers = self._collect_mask_layers()
        key = (box, round(scale, 4), self._detail_signature(params, layers, lens, upright))
        if key == self._detail_last_key and canvas._detail_pixmap is not None:
            return

        roi_params = strip_geometry(params)
        roi_extra = dict(roi_params.get("extra") or {})
        roi_extra["lens_blur"] = None
        roi_params["extra"] = roi_extra
        filt = roi_params.get("filter")
        lut = self._get_lut(filt[0]) if filt else None

        out_w = max(1, int(round((fx1 - fx0) * scale)))
        out_h = max(1, int(round((fy1 - fy0) * scale)))
        norm_box = (fx0 / full_w, fy0 / full_h, fx1 / full_w, fy1 / full_h)
        mask_roi = crop_mask_layers(layers, norm_box, (out_w, out_h))
        context = {
            "offset": (fx0 * scale, fy0 * scale),
            "full_size": (full_w * scale, full_h * scale),
            "scale": scale,
        }
        self._detail_seq += 1
        self._detail_last_key = key
        self._detail_pending = (
            self._detail_seq, self._original_full, lens, upright, box, scale,
            roi_params, lut, mask_roi, context,
        )
        if self._detail_worker is None:
            self._start_next_detail_render()

    def _start_next_detail_render(self):
        request = self._detail_pending
        self._detail_pending = None
        if request is None:
            return
        (seq, full_image, lens, upright, box, scale,
         roi_params, lut, mask_roi, context) = request
        worker = DetailRegionWorker(
            seq, full_image, lens, upright, box, scale, roi_params,
            lut=lut, mask_layers=mask_roi, context=context, parent=self,
        )
        worker.rendered.connect(self._on_detail_rendered)
        worker.failed.connect(self._on_detail_failed)
        worker.finished.connect(self._on_detail_worker_finished)
        self._detail_worker = worker
        worker.start()

    def _on_detail_rendered(self, seq, image, box):
        if seq != self._detail_seq or self._detail_pending is not None:
            return
        if self._original is None or self._original_full is None:
            return
        if not self._detail_conditions_ok():
            return
        full_w, full_h = self._original_full.size
        pw, ph = self._original.size
        if pw <= 0 or ph <= 0:
            return
        src_rect = (
            box[0] * pw / full_w, box[1] * ph / full_h,
            box[2] * pw / full_w, box[3] * ph / full_h,
        )
        self._canvas.set_detail_image(image, src_rect)

    def _on_detail_failed(self, seq, message):
        log.warning("细节区域渲染失败：%s", message)

    def _on_detail_worker_finished(self):
        worker = self._detail_worker
        self._detail_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._detail_pending is not None:
            self._start_next_detail_render()

    def _open_log_folder(self):
        """打开本地日志目录（帮助菜单）。"""
        directory = log_dir()
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, "打开日志文件夹", f"无法创建日志目录：\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(directory))
        self.statusBar().showMessage(f"日志目录：{directory}（auroramate.log）")

    def _check_updates(self):
        """后台检查 GitHub Releases 是否有新版本。"""
        if getattr(self, "_update_worker", None) is not None:
            return
        worker = UpdateCheckWorker(self)
        worker.checked.connect(self._on_update_checked)
        self._update_worker = worker
        self.statusBar().showMessage("正在检查更新...")
        worker.start()

    def _on_update_checked(self, tag, url, error):
        worker = getattr(self, "_update_worker", None)
        self._update_worker = None
        if worker is not None:
            worker.deleteLater()
        if error or not tag:
            detail = error or "没有获取到版本信息"
            self.statusBar().showMessage("检查更新失败。")
            QMessageBox.warning(
                self, "检查更新",
                f"检查更新失败：{detail}\n\n"
                f"可以稍后重试，或手动前往 {RELEASES_PAGE} 查看最新版本。",
            )
            return
        current = app_version()
        if is_newer(tag, current):
            answer = QMessageBox.question(
                self, "检查更新",
                f"发现新版本 {tag}（当前 v{current}）。\n\n是否打开下载页面？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
            )
            if answer == QMessageBox.Yes:
                QDesktopServices.openUrl(QUrl(url or RELEASES_PAGE))
            self.statusBar().showMessage(f"发现新版本 {tag}")
        else:
            self.statusBar().showMessage(f"当前已是最新版本（v{current}）。")
            QMessageBox.information(
                self, "检查更新", f"当前已是最新版本（v{current}，远端最新 {tag}）。"
            )

    def _show_shortcuts(self):
        QMessageBox.information(
            self, "快捷键一览",
            "文件\n"
            "  Ctrl+O        打开照片\n"
            "  Ctrl+S        另存为导出\n"
            "  Ctrl+Q        退出\n\n"
            "编辑\n"
            "  Ctrl+Z        撤销\n"
            "  Ctrl+Y / Ctrl+Shift+Z   重做\n"
            "  Ctrl+Shift+C  复制当前调整参数\n"
            "  Ctrl+Shift+V  粘贴调整参数（可撤销）\n\n"
            "查看\n"
            "  空格（按住）   临时查看原图\n"
            "  + / =         放大\n"
            "  -             缩小\n"
            "  0             适应窗口\n"
            "  1             实际大小 1:1\n"
            "  Ctrl+滚轮      以鼠标位置为中心缩放\n"
            "  双击画面       切换适应窗口 / 2×\n\n"
            "帮助\n"
            "  F1            快捷键一览",
        )

    def _show_about(self):
        QMessageBox.about(
            self, "关于 AuroraMate",
            f"AuroraMate v{app_version()}\n一个正在成长中的修图软件。",
        )

    # ---------- 界面偏好、最近文件、拖拽与退出 ----------

    def _default_right_width(self):
        """按各分页卡片的自然宽度算出右栏默认宽度，刚好容纳全部卡片。"""
        need = 0
        for i in range(self._tabs.count()):
            page = self._tabs.widget(i)
            if page is None:
                continue
            if isinstance(page, QScrollArea):
                content = page.widget()
                width = content.sizeHint().width() if content is not None else 0
                width += 26  # 垂直滚动条 + 边框
            else:
                # 普通分页按最小自然宽度算，长说明文字会自动换行
                width = page.minimumSizeHint().width()
            need = max(need, width)
        need += 18  # 右栏布局边距 + 分页边框
        return max(RIGHT_DEFAULT_MIN, min(RIGHT_MAX_WIDTH, int(need)))

    def _restore_settings(self):
        """启动时恢复窗口几何、左右栏宽度与上次分页。"""
        settings = get_settings()
        geometry = settings.value("window/geometry")
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except Exception:
                pass
        default_right = self._default_right_width()
        try:
            layout_version = int(settings.value("ui/layout_version", 1, type=int) or 1)
        except (TypeError, ValueError):
            layout_version = 1
        if layout_version >= LAYOUT_SETTINGS_VERSION:
            try:
                right = int(settings.value("ui/right_width", default_right, type=int)
                            or default_right)
            except (TypeError, ValueError):
                right = default_right
        else:
            # 旧版本没有记录左栏宽度/右栏默认偏窄，升级后首次启动用新的合适默认值
            right = default_right
        right = max(RIGHT_MIN_WIDTH, min(RIGHT_MAX_WIDTH, right))
        try:
            left = int(settings.value("ui/left_width", LEFT_DEFAULT_WIDTH, type=int)
                       or LEFT_DEFAULT_WIDTH)
        except (TypeError, ValueError):
            left = LEFT_DEFAULT_WIDTH
        left = max(LEFT_MIN_WIDTH, min(LEFT_MAX_WIDTH, left))
        if layout_version < LAYOUT_SETTINGS_VERSION:
            left = LEFT_DEFAULT_WIDTH
        self._pending_panel_widths = (left, right)
        self._apply_panel_widths(left, right)
        try:
            tab = int(settings.value("ui/tab_index", 0, type=int) or 0)
        except (TypeError, ValueError):
            tab = 0
        if 0 <= tab < self._tabs.count():
            self._tabs.setCurrentIndex(tab)

    def _apply_panel_widths(self, left=None, right=None):
        """把左/右栏设成指定宽度（左 190~360，右 280~560），中间画布占剩余空间。"""
        total = self._main_splitter.width()
        if total < 400:
            total = max(400, self.width() - 12)
        default_right = self._default_right_width()
        sizes = self._main_splitter.sizes()
        if left is None:
            left = sizes[0] if len(sizes) >= 3 and sizes[0] > 0 else LEFT_DEFAULT_WIDTH
        if right is None:
            right = sizes[2] if len(sizes) >= 3 and sizes[2] > 0 else default_right
        left = max(LEFT_MIN_WIDTH, min(LEFT_MAX_WIDTH, int(left)))
        right = max(RIGHT_MIN_WIDTH, min(RIGHT_MAX_WIDTH, int(right)))
        center_min = 160
        if left + right + center_min > total:
            excess = left + right + center_min - total
            shrink_right = min(excess, max(0, right - RIGHT_MIN_WIDTH))
            right -= shrink_right
            excess -= shrink_right
            shrink_left = min(excess, max(0, left - LEFT_MIN_WIDTH))
            left -= shrink_left
            excess -= shrink_left
            if excess > 0:
                right = max(RIGHT_MIN_WIDTH, right - excess)
        center = max(1, total - left - right)
        self._main_splitter.setSizes([left, center, right])

    def _apply_right_width(self, right):
        """兼容旧接口：只改右栏宽度，左栏保持当前值。"""
        self._apply_panel_widths(None, right)

    def _apply_left_width(self, left):
        """只改左栏宽度，右栏保持当前值。"""
        self._apply_panel_widths(left, None)

    def showEvent(self, event):
        super().showEvent(event)
        # 首次显示后再套一次左右栏宽度：Qt 在 show 过程中会按布局重新分配尺寸
        if getattr(self, "_pending_panel_widths", None) is not None:
            QTimer.singleShot(0, self._apply_pending_panel_widths)

    def _apply_pending_panel_widths(self):
        pending = getattr(self, "_pending_panel_widths", None)
        if pending is None:
            return
        if self._main_splitter.width() < 400:
            # 布局还没完成，下一轮事件循环再试
            QTimer.singleShot(0, self._apply_pending_panel_widths)
            return
        self._pending_panel_widths = None
        self._apply_panel_widths(*pending)

    def _save_window_settings(self):
        settings = get_settings()
        settings.setValue("window/geometry", self.saveGeometry())
        sizes = self._main_splitter.sizes()
        if len(sizes) >= 3:
            settings.setValue("ui/left_width", int(sizes[0]))
            settings.setValue("ui/right_width", int(sizes[2]))
        settings.setValue("ui/layout_version", LAYOUT_SETTINGS_VERSION)
        settings.setValue("ui/tab_index", int(self._tabs.currentIndex()))
        settings.sync()

    def _refresh_recent_menu(self):
        menu = getattr(self, "_recent_menu", None)
        if menu is None:
            return
        menu.clear()
        self._recent = load_recent_files()
        if not self._recent:
            empty = QAction("（暂无最近打开）", self)
            empty.setEnabled(False)
            menu.addAction(empty)
            return
        for path in self._recent:
            action = QAction(path, self)
            action.triggered.connect(
                lambda checked=False, p=path: self._open_recent(p)
            )
            menu.addAction(action)
        menu.addSeparator()
        clear_action = QAction("清除最近记录", self)
        clear_action.triggered.connect(self._clear_recent)
        menu.addAction(clear_action)

    def _open_recent(self, path):
        if not os.path.isfile(path):
            QMessageBox.information(self, "最近打开", f"文件不存在或已移动：\n{path}")
            remove_recent_file(path)
            self._refresh_recent_menu()
            return
        self._load_image_path(path)

    def _clear_recent(self):
        clear_recent_files()
        self._refresh_recent_menu()
        self.statusBar().showMessage("已清除最近打开记录")

    @staticmethod
    def _dropped_image_path(event):
        """从拖放事件中取第一个受支持的本地图片路径。"""
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if path.lower().endswith(OPEN_EXTS):
                return path
        return None

    def dragEnterEvent(self, event):
        if self._dropped_image_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._dropped_image_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        path = self._dropped_image_path(event)
        if path is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self._load_image_path(path)

    def keyPressEvent(self, event):
        """按住空格临时查看原图（松开恢复）。"""
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            if self._original is not None and not self._comparing:
                self._show_original()
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            if self._comparing:
                self._show_adjusted()
                event.accept()
                return
        super().keyReleaseEvent(event)

    def _confirm_close(self):
        """有未导出编辑时询问：另存为并退出 / 不保存退出 / 取消。"""
        box = QMessageBox(self)
        box.setWindowTitle("退出 AuroraMate")
        box.setIcon(QMessageBox.Question)
        box.setText("当前编辑还没有导出，确定要退出吗？")
        save_btn = box.addButton("另存为并退出", QMessageBox.AcceptRole)
        discard_btn = box.addButton("不保存退出", QMessageBox.DestructiveRole)
        cancel_btn = box.addButton("取消", QMessageBox.RejectRole)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return "save"
        if clicked is discard_btn:
            return "discard"
        return "cancel"

    def closeEvent(self, event):
        if getattr(self, "_batch_worker", None) is not None:
            QMessageBox.information(
                self, "批量导出", "批量导出还在进行中，请等待完成或先点击取消再关闭。"
            )
            event.ignore()
            return
        if self._dirty and self.isVisible():
            choice = self._confirm_close()
            if choice == "cancel":
                event.ignore()
                return
            if choice == "save" and not self._save_image():
                event.ignore()
                return
        if self.isVisible():
            self._save_window_settings()
        # 景深估算线程最多跑一秒左右，关窗前等它结束，避免 QThread 被提前销毁
        worker = getattr(self, "_depth_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(5000)
        preview_worker = getattr(self, "_preview_worker", None)
        if preview_worker is not None and preview_worker.isRunning():
            self._preview_pending = None
            preview_worker.wait(5000)
        detail_timer = getattr(self, "_detail_timer", None)
        if detail_timer is not None:
            detail_timer.stop()
        detail_worker = getattr(self, "_detail_worker", None)
        if detail_worker is not None and detail_worker.isRunning():
            self._detail_pending = None
            self._detail_seq += 1
            detail_worker.wait(8000)
        event.accept()
