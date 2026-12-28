"""AI 扩图界面与结果接入测试（离屏运行）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.outpaint_engine import pad_mask  # noqa: E402
from app.main_window import MainWindow  # noqa: E402


class OutpaintUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()

    def tearDown(self):
        self.window.deleteLater()

    def test_group_choices_and_initial_state(self):
        window = self.window
        group = window._outpaint_group
        self.assertIsInstance(group, QGroupBox)
        self.assertEqual(group.title(), "AI 扩图 · LaMa")
        ai_page = window._tabs.widget(window._tabs.count() - 1)
        self.assertIn(group, ai_page.findChildren(QGroupBox))
        self.assertEqual(window._outpaint_choice.count(), 3)
        self.assertAlmostEqual(float(window._outpaint_choice.currentData()), 0.2)
        self.assertFalse(window._outpaint_button.isEnabled())
        self.assertTrue(window._outpaint_status.text())

    def test_button_enabled_after_image_when_available(self):
        window = self.window
        original = Image.new("RGB", (40, 30), (20, 40, 60))
        window._original_full = original
        window._original = original.copy()
        window._original_fast = original.copy()
        window._canvas.set_image(original)
        window._update_outpaint_controls()
        self.assertEqual(
            window._outpaint_button.isEnabled(), window._outpaint_available
        )

    def test_finish_expands_base_and_keeps_mask_centered(self):
        window = self.window
        original = Image.new("RGB", (40, 30), (10, 20, 30))
        ImageDraw.Draw(original).rectangle((10, 8, 28, 20), fill=(210, 160, 50))
        window._original_full = original
        window._original = original.copy()
        window._original_fast = original.copy()
        window._canvas.set_image(original)

        old_mask = np.zeros((30, 40), dtype=np.float32)
        old_mask[5:15, 10:25] = 1.0
        window._canvas.set_mask(old_mask)

        pad_x, pad_y = 10, 8
        expanded = Image.new("RGB", (60, 46), (90, 90, 90))
        expanded.paste(original, (pad_x, pad_y))
        window._outpaint_source_id = id(original)
        window._outpaint_pad = (pad_x, pad_y)
        window._outpaint_ratio = 0.2
        window._outpaint_mask_full = pad_mask(old_mask, pad_x, pad_y)

        window._on_ai_outpaint_finished(expanded, 1.3)

        self.assertIs(window._original_full, expanded)
        self.assertEqual(window._original_full.size, (60, 46))
        self.assertEqual(window._original.size, (60, 46))
        mask = window._canvas.mask()
        self.assertIsNotNone(mask)
        self.assertEqual(mask.shape, (46, 60))
        np.testing.assert_allclose(
            mask[pad_y:pad_y + 30, pad_x:pad_x + 40], old_mask, atol=1e-4
        )
        self.assertTrue(np.all(mask[:pad_y] == 0))
        self.assertTrue(np.all(mask[:, :pad_x] == 0))
        self.assertTrue(window._history[-1].label.startswith("AI 扩图 +20%"))
        self.assertIn("AI 扩图完成", window.statusBar().currentMessage())

    def test_stale_result_is_discarded(self):
        window = self.window
        current = Image.new("RGB", (40, 30), (10, 20, 30))
        window._original_full = current
        window._original = current.copy()
        window._original_fast = current.copy()
        window._canvas.set_image(current)
        window._outpaint_source_id = id(current) + 1
        window._outpaint_mask_full = None

        window._on_ai_outpaint_finished(Image.new("RGB", (60, 46)), 0.5)
        self.assertIs(window._original_full, current)
        self.assertIn("已丢弃", window.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main()
