"""扩展调色面板、曲线控件与旋转翻转的离屏界面测试。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox, QSlider  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.curve_widget import CurveWidget  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from engine.extra import DEFAULT_EXTRA, is_identity_extra  # noqa: E402


def sample_image():
    img = Image.new("RGB", (120, 80), (110, 145, 190))
    d = ImageDraw.Draw(img)
    for x in range(0, 120, 12):
        d.rectangle((x, 0, x + 5, 80), fill=(225, 185, 60))
    return img


class CurveWidgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget = CurveWidget()
        self.widget.resize(240, 160)

    def test_paint_with_histogram(self):
        self.widget.set_histogram(list(range(256)))
        self.widget.set_points([[0, 0], [0.4, 0.7], [1, 1]])
        pixmap = self.widget.grab()
        self.assertFalse(pixmap.isNull())

    def test_add_move_and_delete_point(self):
        w, h = self.widget.width(), self.widget.height()
        # 双击空白加一个控制点
        pos = QPointF(w * 0.5, h * 0.3)
        self.widget.mouseDoubleClickEvent(QMouseEvent(
            QEvent.MouseButtonDblClick, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
        ))
        self.assertEqual(len(self.widget.points()), 3)
        # 拖动它
        self.widget._active = 1
        self.widget.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, QPointF(w * 0.6, h * 0.25),
            Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        ))
        self.assertAlmostEqual(self.widget.points()[1][0], 0.6, places=1)
        # 双击该点删除
        self.widget.mouseDoubleClickEvent(QMouseEvent(
            QEvent.MouseButtonDblClick, QPointF(w * 0.6, h * 0.25),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
        ))
        self.assertEqual(len(self.widget.points()), 2)
        self.assertTrue(self.widget.is_identity())

    def test_endpoints_not_removable(self):
        self.widget.mouseDoubleClickEvent(QMouseEvent(
            QEvent.MouseButtonDblClick, QPointF(14, 146),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
        ))
        self.assertEqual(len(self.widget.points()), 2)


class ExtraPanelUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        img = sample_image()
        self.window._original_full = img
        self.window._original = img.copy()
        self.window._original_fast = img.copy()
        self.window._canvas.set_image(self.window._original)
        self.window._history[0].image_ref = self.window._current_image_ref()
        self.window._render()

    def tearDown(self):
        self.window.close()

    def test_groups_exist_and_tab_order_unchanged(self):
        self.assertEqual(
            [self.window._tabs.tabText(i) for i in range(self.window._tabs.count())],
            ["调整", "裁剪", "蒙版", "滤镜", "效果", "修饰", "AI 功能"],
        )
        titles = [g.title() for g in self.window._adjust_page.findChildren(QGroupBox)]
        for name in ("基础", "曲线", "色阶", "自动色调"):
            self.assertIn(name, titles)
        self.assertIn(self.window._clarity_slider, self.window._basic_group.findChildren(QSlider))
        self.assertIn(self.window._dehaze_slider, self.window._basic_group.findChildren(QSlider))
        self.assertEqual(self.window._transform_group.title(), "旋转与翻转")

    def test_clarity_and_dehaze_affect_render_and_history(self):
        before = self.window._current.copy()
        self.window._clarity_slider.setValue(60)
        self.window._clarity_slider.sliderReleased.emit()
        self.assertEqual(self.window._current_extra()["clarity"], 60)
        self.assertFalse(np.array_equal(np.asarray(before), np.asarray(self.window._current)))
        self.assertIn("清晰度", self.window._history[-1].label)

        self.window._dehaze_slider.setValue(40)
        self.window._dehaze_slider.sliderReleased.emit()
        self.assertEqual(self.window._current_extra()["dehaze"], 40)
        self.assertIn("去雾", self.window._history[-1].label)

    def test_curves_and_levels_and_reset(self):
        self.window._curve_widgets["master"].curveDragStarted.emit()
        self.window._curve_widgets["master"].set_points([[0, 0], [0.5, 0.85], [1, 1]])
        self.window._curve_widgets["master"].curveChanged.emit()
        self.window._curve_widgets["master"].curveDragFinished.emit()
        self.assertIn("master", (self.window._current_extra()["curves"] or {}))
        self.assertIn("曲线", self.window._history[-1].label)

        self.window._level_sliders["gamma"].setValue(150)
        self.window._level_sliders["gamma"].sliderReleased.emit()
        self.assertIsNotNone(self.window._current_extra()["levels"])

        self.window._reset()
        self.assertTrue(is_identity_extra(self.window._current_extra()))

    def test_auto_tone_and_undo(self):
        before = self.window._current.copy()
        self.window._auto_tone_button.click()
        self.assertIsNotNone(self.window._current_extra()["auto_tone"])
        self.assertIn("自动色调", self.window._history[-1].label)
        self.assertFalse(np.array_equal(np.asarray(before), np.asarray(self.window._current)))
        self.window._undo()
        self.assertIsNone(self.window._current_extra()["auto_tone"])

    def test_rotate_and_flip_change_base_and_can_undo(self):
        w, h = self.window._original_full.size
        mask = np.zeros((h, w), dtype=np.float32)
        mask[0, 0] = 1.0
        self.window._canvas.set_mask(mask)

        self.window._rotate_right_button.click()
        self.assertEqual(self.window._original_full.size, (h, w))
        self.assertEqual(self.window._canvas.mask().shape, (w, h))
        self.assertIn("旋转 90°", self.window._history[-1].label)

        self.window._flip_h_button.click()
        self.assertEqual(self.window._original_full.size, (h, w))
        self.assertIn("水平翻转", self.window._history[-1].label)

        self.window._undo()
        self.assertNotIn("水平翻转", self.window._history[self.window._history_index].label)
        self.window._undo()
        self.assertEqual(self.window._original_full.size, (w, h))

    def test_extra_saved_and_restored_in_history(self):
        self.window._clarity_slider.setValue(45)
        self.window._clarity_slider.sliderReleased.emit()
        self.window._auto_tone_button.click()
        self.window._undo()
        self.assertEqual(self.window._current_extra()["clarity"], 45)
        self.assertIsNone(self.window._current_extra()["auto_tone"])
        self.window._redo()
        self.assertIsNotNone(self.window._current_extra()["auto_tone"])

    def test_preset_roundtrip_includes_extra(self):
        from engine.presets import make_preset, save_preset, load_preset
        import tempfile
        self.window._clarity_slider.setValue(35)
        self.window._clarity_slider.sliderReleased.emit()
        payload = make_preset(
            "测试", self.window._current_state()[:5], self.window._current_state()[5:],
            self.window._current_local(), extra=self.window._current_extra(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            loaded = load_preset(save_preset(payload, tmp))
        self.assertEqual(loaded["extra"]["clarity"], 35)


if __name__ == "__main__":
    unittest.main()
