"""五段影调直方图控件与主窗口联动测试（离屏）。"""

import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.histogram_widget import HistogramWidget  # noqa: E402


class HistogramWidgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_five_zone_names_and_mapping(self):
        hist = HistogramWidget()
        hist.resize(500, 150)
        self.assertEqual(hist.ZONE_NAMES, ("黑色", "阴影", "中间调", "高光", "白色"))
        self.assertEqual(hist.tones(), (0, 0, 0, 0, 0))
        for zone in range(5):
            x = (zone + 0.5) * 100
            self.assertEqual(hist._zone_at(x), zone)
        self.assertIsNone(hist._zone_at(-1))
        self.assertIsNone(hist._zone_at(500))

    def test_set_tones_roundtrip(self):
        hist = HistogramWidget()
        hist.set_tones(-10, 20, 0, -5, 15)
        self.assertEqual(hist.tones(), (-10, 20, 0, -5, 15))

    def test_drag_emits_five_values(self):
        hist = HistogramWidget()
        hist.resize(500, 150)
        hist.set_image(Image.new("RGB", (40, 30), (128, 128, 128)))
        got = []
        hist.tonesChanged.connect(lambda *args: got.append(args))
        hist.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, QPointF(350, 80),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        ))
        hist.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, QPointF(350, 40),
            Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
        ))
        hist.mouseReleaseEvent(QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(350, 40),
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier,
        ))
        self.assertTrue(got)
        self.assertEqual(len(got[-1]), 5)
        self.assertGreater(got[-1][3], 0, "在第 4 区（高光）向上拖应抬高对应值")
        self.assertEqual(got[-1][:3], (0, 0, 0))
        self.assertEqual(got[-1][4], 0)
        self.assertFalse(hist.grab().isNull())

    def test_paint_empty_and_with_image(self):
        hist = HistogramWidget()
        hist.resize(300, 150)
        self.assertFalse(hist.grab().isNull())
        hist.set_image(Image.new("RGB", (32, 24), (60, 120, 200)))
        self.assertFalse(hist.grab().isNull())

    def test_painted_histogram_is_smoothed(self):
        hist = HistogramWidget()
        hist.resize(320, 150)
        hist.set_image(Image.new("RGB", (32, 24), (60, 120, 200)))
        self.assertFalse(hist.grab().isNull())
        # 平滑函数不应修改原始 _hist 统计数据
        before = hist._hist.copy()
        hist._smooth_hist(hist._hist)
        self.assertTrue(np.array_equal(hist._hist, before))


class HistogramWindowIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        from app.main_window import MainWindow
        self.window = MainWindow()
        self.img_path = os.path.join(self.tmp.name, "photo.png")
        Image.new("RGB", (60, 40), (120, 120, 120)).save(self.img_path)

    def tearDown(self):
        self.window._dirty = False
        self.window.close()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def test_histogram_drag_creates_history_and_undo_restores(self):
        w = self.window
        self.assertTrue(w._load_image_path(self.img_path))
        hist = w._histogram
        hist.resize(500, 150)
        # 在第 1 区（黑色）向上拖，产生黑色 +N%
        hist.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, QPointF(50, 90),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        ))
        hist.mouseMoveEvent(QMouseEvent(
            QEvent.MouseMove, QPointF(50, 50),
            Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
        ))
        hist.mouseReleaseEvent(QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(50, 50),
            Qt.LeftButton, Qt.NoButton, Qt.NoModifier,
        ))
        self.assertGreater(hist.tones()[0], 0)
        self.assertEqual(len(w._current_state()), 10)
        self.assertIn("黑色", w._history[-1].label)
        self.assertEqual(w._history[-1].state[5], hist.tones()[0])
        w._undo()
        self.assertEqual(hist.tones(), (0, 0, 0, 0, 0))

    def test_preset_roundtrip_with_window_tones(self):
        from engine.presets import load_preset, make_preset, save_preset
        w = self.window
        self.assertTrue(w._load_image_path(self.img_path))
        w._histogram.set_tones(5, -10, 15, -20, 25)
        state = w._current_state()
        payload = make_preset("五段影调", state[:5], state[5:], w._current_local())
        with tempfile.TemporaryDirectory() as tmp:
            loaded = load_preset(save_preset(payload, tmp))
        self.assertEqual(loaded["tones"], [5, -10, 15, -20, 25])
        w._histogram.set_tones(0, 0, 0, 0, 0)
        w._apply_preset("五段影调") if False else None
        w._apply_preset_payload(loaded, "套用配方：五段影调", "ok")
        self.assertEqual(w._histogram.tones(), (5, -10, 15, -20, 25))


if __name__ == "__main__":
    unittest.main(verbosity=2)
