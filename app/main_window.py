"""主窗口（app 层）：界面组装与交互逻辑。"""

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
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

TOOLS = (
    ("关闭", PhotoCanvas.TOOL_NONE),
    ("线性", PhotoCanvas.TOOL_LINEAR),
    ("径向", PhotoCanvas.TOOL_RADIAL),
    ("画笔", PhotoCanvas.TOOL_BRUSH),
    ("橡皮", PhotoCanvas.TOOL_ERASER),
)


@dataclass
class HistoryStep:
    """一步历史：滑块状态 + 局部亮度 + 蒙版副本 + 图像引用 + 描述。

    image_ref 指向该步骤对应的 (full, preview, fast) 三图组，
    普通步骤共享同一引用，裁剪步骤指向新图组——撤销/跳转时能恢复正确图像。
    """

    state: tuple
    local: int
    mask: object  # numpy 数组副本或 None
    label: str
    image_ref: object = None  # (full, preview, fast) 元组，共享引用


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AuroraMate")
        self.resize(1180, 720)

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

        self._history = [HistoryStep(ZERO_STATE, 0, None, "原始状态")]
        self._history_index = 0
        self._drag_start = None  # 滑块拖拽起点（数值）
        self._mask_drag_snapshot = None  # 蒙版拖拽前的副本

        # 右侧：画布 + 直方图
        self._canvas = PhotoCanvas()
        self._canvas.setText("还没打开照片\n用菜单 文件 → 打开 选一张图")
        self._canvas.maskDragStarted.connect(self._on_mask_drag_started)
        self._canvas.maskChanged.connect(self._on_mask_changed)
        self._canvas.maskDragFinished.connect(self._on_mask_drag_finished)
        self._histogram = HistogramWidget()
        self._histogram.tonesChanged.connect(self._on_tones_changed)
        self._histogram.dragStarted.connect(self._on_tone_drag_started)
        self._histogram.dragFinished.connect(self._on_tone_drag_finished)

        right = QVBoxLayout()
        right.addWidget(self._canvas, stretch=1)
        right.addWidget(self._histogram)

        # 左侧面板：上面是三个功能分页（调整 / 蒙版 / 裁剪），
        # 分页外面、面板底部固定显示历史步骤（任何分页下都能看到）。
        self._tabs = QTabWidget()

        # ===== 分页 1：调整 =====
        adjust_page = QWidget()
        adjust_layout = QVBoxLayout(adjust_page)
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
        tool_row = QHBoxLayout()
        for name, tool in TOOLS:
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setChecked(tool == PhotoCanvas.TOOL_NONE)
            btn.clicked.connect(lambda checked, t=tool: self._select_tool(t))
            self._tool_group.addButton(btn)
            self._tool_buttons[tool] = btn
            tool_row.addWidget(btn)
        mask_layout.addLayout(tool_row)

        self._local_slider = QSlider(Qt.Horizontal)
        self._local_slider.setRange(-255, 255)
        self._local_slider.setValue(0)
        self._local_slider.valueChanged.connect(self._on_local_changed)
        self._local_label = QLabel("局部亮度: 0")
        mask_layout.addLayout(self._slider_row("局部亮度", self._local_slider, self._local_label))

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

        # 分页占满上方，历史步骤固定在底部常驻
        panel = QVBoxLayout()
        panel.addWidget(self._tabs, stretch=1)
        panel.addWidget(QLabel("历史步骤"))
        self._history_list = QListWidget()
        self._history_list.setMaximumHeight(150)
        self._history_list.currentRowChanged.connect(self._on_history_clicked)
        panel.addWidget(self._history_list)

        panel_widget = QWidget()
        panel_widget.setLayout(panel)
        panel_widget.setMaximumWidth(300)

        layout = QHBoxLayout()
        layout.addWidget(panel_widget)
        layout.addLayout(right, stretch=1)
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
        """把当前完整状态（滑块+局部亮度+蒙版+图像引用）记为一步历史。"""
        state = self._current_state()
        local = self._local_slider.value()
        mask = None if self._canvas.mask() is None else self._canvas.mask().copy()
        image_ref = self._current_image_ref()
        cur = self._history[self._history_index]
        same_images = cur.image_ref is not None and all(
            a is b for a, b in zip(image_ref, cur.image_ref)
        )
        if not force and state == cur.state and local == cur.local \
                and self._masks_equal(mask, cur.mask) and same_images:
            return
        self._history = self._history[: self._history_index + 1]
        self._history.append(HistoryStep(state, local, mask, label, image_ref))
        self._history_index = len(self._history) - 1
        self._update_history_actions()
        self._refresh_history_list()

    @staticmethod
    def _masks_equal(a, b):
        if a is None or b is None:
            return a is b
        return a.shape == b.shape and bool(np.array_equal(a, b))

    def _apply_state(self, step):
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
        self._local_slider.blockSignals(True)
        self._local_slider.setValue(step.local)
        self._local_slider.blockSignals(False)
        self._local_label.setText(f"局部亮度: {step.local}")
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

    def _on_local_changed(self, value):
        self._local_label.setText(f"局部亮度: {value}")
        if self._interacting:
            self._request_render()
        else:
            self._render()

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
        self._snapshot("清除蒙版")
        self._render()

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

    # ---------- 文件与渲染 ----------

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开照片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp);;所有文件 (*)"
        )
        if not path:
            return
        try:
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
        self._local_slider.setValue(0)
        self._canvas.set_mask(None)
        self._history = [HistoryStep(ZERO_STATE, 0, None, "原始状态", self._current_image_ref())]
        self._history_index = 0
        self._update_history_actions()
        self._refresh_history_list()
        self._render()
        fw, fh = self._original_full.size
        pw, ph = self._original.size
        self.setWindowTitle(f"AuroraMate - {path.split('/')[-1]}")
        if is_preview:
            self.statusBar().showMessage(
                f"已打开：{fw} × {fh} 像素（编辑预览 {pw} × {ph}，保存时按原尺寸输出）"
            )
        else:
            self.statusBar().showMessage(f"已打开：{fw} × {fh} 像素")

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

    def _reset(self):
        # 归零所有调整：五项滑块 + 直方图色调 + 局部亮度 + 蒙版
        self._reset_sliders()
        self._local_slider.setValue(0)
        self._local_label.setText("局部亮度: 0")
        self._canvas.set_mask(None)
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

        local = self._local_slider.value()
        if mask is not None and local != 0:
            locally_adjusted = adjust_brightness(result, local)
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
