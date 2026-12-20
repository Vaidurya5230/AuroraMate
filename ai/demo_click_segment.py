"""交互式主体识别 demo：打开一张图，鼠标点哪里就选中哪块物体。

运行： .venv/Scripts/python.exe ai/demo_click_segment.py [可选图片路径]

操作：
  - 菜单 文件→打开 选图
  - 左键点击图片：选中该点所在物体（点树选树、点人 seleciona人）
  - Shift+左键：排除该点（用于精修，比如选中后又想挖掉一块）
  - 右侧显示当前蒙版预览和得分
"""

import os
import sys

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from segment_anything import Segmenter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AuroraMate AI · 点击选区 demo")
        self.resize(1200, 760)
        self.segmenter = None
        self.image = None       # RGB numpy (H, W, 3)
        self.mask = None        # float32 (H, W)
        self.score = 0.0
        self.points = []        # 点击历史 [(x, y, label)]

        # 左侧：图片显示
        self.image_label = QLabel("请先打开一张图片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background: #2b2b2b; color: #aaa;")
        self.image_label.setMinimumSize(640, 480)
        self.image_label.mousePressEvent = self._on_click

        # 右侧：控制 + 蒙版预览
        right = QVBoxLayout()
        right.addWidget(QLabel("SAM 点提示分割"))
        self.info = QLabel("状态：未加载模型")
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        self.mask_label = QLabel("蒙版预览")
        self.mask_label.setAlignment(Qt.AlignCenter)
        self.mask_label.setStyleSheet("background: #1e1e1e;")
        self.mask_label.setMinimumSize(320, 240)
        right.addWidget(self.mask_label)
        self.clear_btn = QPushButton("清除选区")
        self.clear_btn.clicked.connect(self._clear)
        right.addWidget(self.clear_btn)
        right.addStretch()

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.image_label, stretch=2)
        layout.addLayout(right, stretch=1)
        self.setCentralWidget(central)

        self._create_menu()

    def _create_menu(self):
        file_menu = self.menuBar().addMenu("文件")
        open_act = QAction("打开...", self)
        open_act.setShortcut("Ctrl+O")
        open_act.triggered.connect(self._open)
        file_menu.addAction(open_act)

    def _open(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "打开图片", "", "图片 (*.png *.jpg *.jpeg *.bmp *.webp)"
            )
        if not path:
            return
        from PIL import Image
        self.image = np.array(Image.open(path).convert("RGB"))
        self.points = []
        self.mask = None
        self.info.setText("正在加载 SAM 模型（首次约几秒）...")
        QApplication.processEvents()
        try:
            if self.segmenter is None:
                self.segmenter = Segmenter(model_type="vit_b")
            self.segmenter.set_image(self.image)
            self.info.setText(
                f"已加载：{os.path.basename(path)}  {self.image.shape[1]}×{self.image.shape[0]}\n"
                "左键点击图片=选中物体，Shift+左键=排除\n"
                "得分：—"
            )
            self._redraw()
        except Exception as e:
            QMessageBox.warning(self, "加载失败", str(e))
            self.info.setText(f"加载失败：{e}")

    def _on_click(self, event):
        if self.image is None or self.segmenter is None:
            return
        # 控件坐标 → 图片坐标（考虑缩放和居中）
        pos = event.position()
        label_w, label_h = self.image_label.width(), self.image_label.height()
        img_h, img_w = self.image.shape[:2]
        scale = min(label_w / img_w, label_h / img_h)
        disp_w, disp_h = int(img_w * scale), int(img_h * scale)
        offset_x = (label_w - disp_w) // 2
        offset_y = (label_h - disp_h) // 2
        x = int((pos.x() - offset_x) / scale)
        y = int((pos.y() - offset_y) / scale)
        if not (0 <= x < img_w and 0 <= y < img_h):
            return

        label = 0 if event.modifiers() & Qt.ShiftModifier else 1
        self.points.append((x, y, label))
        try:
            if len(self.points) == 1:
                mask, score = self.segmenter.click(x, y, positive=bool(label))
            else:
                mask, score = self.segmenter.click_multi(self.points)
            self.mask = mask
            self.score = score
            self.info.setText(
                self.info.text().split("\n得分：")[0]
                + f"\n得分：{score:.3f}   点击次数：{len(self.points)}（Shift+点击=排除）"
            )
            self._redraw()
        except Exception as e:
            self.info.setText(f"分割失败：{e}")

    def _clear(self):
        self.points = []
        self.mask = None
        self.info.setText(self.info.text().split("\n得分：")[0] + "\n得分：—（已清除）")
        self._redraw()

    def _redraw(self):
        if self.image is None:
            return
        # 图片 + 红色半透明蒙版叠加
        display = self.image.copy()
        if self.mask is not None:
            m = self.mask[..., None]
            display = (display * (1 - m * 0.45) + np.array([255, 60, 60]) * (m * 0.45)).astype(np.uint8)
        h, w = display.shape[:2]
        qimg = QImage(display.tobytes(), w, h, 3 * w, QImage.Format_RGB888)
        self.image_label.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.image_label.width(), self.image_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        )
        # 蒙版黑白预览
        if self.mask is not None:
            m8 = (self.mask * 255).astype(np.uint8)
            mq = QImage(np.repeat(m8[..., None], 3, axis=2).tobytes(), w, h, 3 * w, QImage.Format_RGB888)
            self.mask_label.setPixmap(
                QPixmap.fromImage(mq).scaled(
                    self.mask_label.width(), self.mask_label.height(),
                    Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = DemoWindow()
    w.show()
    if len(sys.argv) > 1:
        w._open(sys.argv[1])
    sys.exit(app.exec())
