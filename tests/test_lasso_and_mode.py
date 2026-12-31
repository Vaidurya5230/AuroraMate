"""套索工具与蒙版页操作模式切换测试（离屏运行）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from app.main_window import MainWindow  # noqa: E402


def _widget_pos(canvas, ix, iy):
    dx, dy, dw, dh = canvas._display_rect
    iw, ih = canvas._image_size
    return QPointF(dx + ix / iw * dw, dy + iy / ih * dh)


def _mouse(canvas, kind, pos, buttons=Qt.LeftButton):
    event = QMouseEvent(
        kind, pos, Qt.LeftButton, buttons, Qt.NoModifier,
    )
    if kind == QEvent.MouseButtonPress:
        canvas.mousePressEvent(event)
    elif kind == QEvent.MouseMove:
        canvas.mouseMoveEvent(event)
    else:
        canvas.mouseReleaseEvent(event)


def draw_lasso(canvas, points):
    pos = [_widget_pos(canvas, x, y) for x, y in points]
    _mouse(canvas, QEvent.MouseButtonPress, pos[0])
    for p in pos[1:]:
        _mouse(canvas, QEvent.MouseMove, p)
    _mouse(canvas, QEvent.MouseButtonRelease, pos[-1])


class LassoCanvasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _canvas(self):
        canvas = PhotoCanvas()
        canvas.resize(800, 600)
        canvas.set_image(Image.new("RGB", (80, 60), (100, 120, 140)))
        return canvas

    def test_lasso_fills_polygon_into_mask(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_LASSO)
        draw_lasso(canvas, [(10, 10), (70, 10), (70, 50), (10, 50)])
        mask = canvas.mask()
        self.assertIsNotNone(mask)
        self.assertEqual(mask.shape, (60, 80))
        self.assertGreater(float(mask[30, 40]), 0.9, "套索内部应被选中")
        self.assertLess(float(mask[0, 0]), 0.05, "套索外部应为 0")
        self.assertEqual(canvas._lasso_points, [])

    def test_lasso_emits_drag_signals(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_LASSO)
        started, finished, changed = [], [], []
        canvas.maskDragStarted.connect(lambda: started.append(1))
        canvas.maskDragFinished.connect(lambda: finished.append(1))
        canvas.maskChanged.connect(lambda: changed.append(1))
        draw_lasso(canvas, [(5, 5), (70, 5), (70, 50), (5, 50)])
        self.assertEqual(len(started), 1)
        self.assertEqual(len(finished), 1)
        self.assertEqual(changed, [], "套索拖动中只画轮廓，不反复重渲染")
        self.assertTrue(np.any(canvas.mask() > 0.5))

    def test_lasso_outside_image_still_finishes(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_LASSO)
        finished = []
        canvas.maskDragFinished.connect(lambda: finished.append(1))
        pos = _widget_pos(canvas, 20, 20)
        _mouse(canvas, QEvent.MouseButtonPress, pos)
        _mouse(canvas, QEvent.MouseButtonRelease, pos)
        self.assertEqual(len(finished), 1)
        # 点得太少（不足 3 个点）不生成选区
        mask = canvas.mask()
        self.assertTrue(mask is None or not np.any(mask))


class MaskModeSwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        img = Image.new("RGB", (80, 60), (100, 120, 140))
        self.window._original_full = img
        self.window._original = img.copy()
        self.window._original_fast = img.copy()
        self.window._canvas.set_image(self.window._original)
        self.window._render()
        self.window.show()
        QApplication.processEvents()

    def tearDown(self):
        self.window._dirty = False
        self.window.close()
        self.window.deleteLater()

    def _combo_key(self):
        combo = self.window._mask_mode_combo
        return combo.currentData()

    def test_default_is_mouse_mode(self):
        w = self.window
        self.assertEqual(self._combo_key(), "mouse")
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_ZOOM)
        self.assertTrue(w._zoom_toggle.isChecked())
        self.assertEqual(w._canvas.cursor().shape(), Qt.OpenHandCursor)

    def test_combo_switches_between_mask_ai_and_mouse(self):
        w = self.window
        w._tabs.setCurrentIndex(w._mask_tab_index)
        combo = w._mask_mode_combo
        # 切换到蒙版：默认用上次的蒙版工具（画笔）
        combo.setCurrentIndex(combo.findData("mask"))
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_BRUSH)
        self.assertTrue(w._tool_buttons[PhotoCanvas.TOOL_BRUSH].isChecked())
        self.assertFalse(w._zoom_toggle.isChecked())
        # 套索按钮被点选后切走再切回「蒙版」应恢复套索
        w._tool_buttons[PhotoCanvas.TOOL_LASSO].click()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_LASSO)
        combo.setCurrentIndex(combo.findData("mouse"))
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_ZOOM)
        combo.setCurrentIndex(combo.findData("mask"))
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_LASSO)
        # 切换到 AI 选区
        combo.setCurrentIndex(combo.findData("ai"))
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_AI)
        self.assertTrue(w._tool_buttons[PhotoCanvas.TOOL_AI].isChecked())
        self.assertFalse(w._zoom_toggle.isChecked())

    def test_tool_buttons_sync_combo(self):
        w = self.window
        w._tabs.setCurrentIndex(w._mask_tab_index)
        w._tool_buttons[PhotoCanvas.TOOL_AI].click()
        self.assertEqual(self._combo_key(), "ai")
        w._tool_buttons[PhotoCanvas.TOOL_BRUSH].click()
        self.assertEqual(self._combo_key(), "mask")
        w._zoom_toggle.setChecked(True)
        self.assertEqual(self._combo_key(), "mouse")
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_ZOOM)

    def test_leaving_mask_tab_switches_to_mouse(self):
        w = self.window
        w._tabs.setCurrentIndex(w._mask_tab_index)
        w._tool_buttons[PhotoCanvas.TOOL_BRUSH].click()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_BRUSH)
        w._tabs.setCurrentIndex(0)  # 退出到调整页
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_ZOOM)
        self.assertEqual(self._combo_key(), "mouse")
        self.assertTrue(w._zoom_toggle.isChecked())
        self.assertFalse(w._tool_buttons[PhotoCanvas.TOOL_BRUSH].isChecked())
        self.assertEqual(w._canvas.cursor().shape(), Qt.OpenHandCursor)

    def test_leaving_mask_tab_after_ai_selection_switches_to_mouse(self):
        w = self.window
        w._tabs.setCurrentIndex(w._mask_tab_index)
        w._tool_buttons[PhotoCanvas.TOOL_AI].click()
        w._tabs.setCurrentIndex(3)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), PhotoCanvas.TOOL_ZOOM)

    def test_lasso_through_main_window_creates_layer_and_history(self):
        w = self.window
        w._tabs.setCurrentIndex(w._mask_tab_index)
        w._tool_buttons[PhotoCanvas.TOOL_LASSO].click()
        draw_lasso(w._canvas, [(10, 10), (70, 10), (70, 50), (10, 50)])
        QApplication.processEvents()
        self.assertEqual(len(w._mask_layers), 1)
        self.assertGreater(float(w._mask_layers[0].mask[30, 40]), 0.9)
        self.assertIn("套索", w._history[w._history_index].label)
        self.assertEqual(w._mask_list.count(), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
