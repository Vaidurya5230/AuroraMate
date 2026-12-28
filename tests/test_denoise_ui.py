"""AI 降噪面板与后台线程的离屏端到端测试。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main_window import MainWindow  # noqa: E402

RUN_REAL = os.environ.get("AURORAMATE_RUN_DENOISE_TEST") == "1"


def sample():
    img = Image.new("RGB", (96, 72), (110, 140, 180))
    d = ImageDraw.Draw(img)
    d.rectangle((20, 16, 70, 52), fill=(225, 180, 60))
    return img


class DenoiseUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = MainWindow()
        img = sample()
        self.w._original_full = img
        self.w._original = img.copy()
        self.w._original_fast = img.copy()
        self.w._canvas.set_image(self.w._original)
        self.w._history[0].image_ref = self.w._current_image_ref()
        self.w._render()
        self.w._refresh_ai_controls()

    def tearDown(self):
        self.w.close()

    def test_denoise_group_replaces_placeholder(self):
        titles = [g.title() for g in self.w.findChildren(QGroupBox)]
        self.assertIn("AI 降噪 · SCUNet", titles)
        self.assertNotIn("AI 降噪", titles)
        self.assertEqual(self.w._denoise_strength.value(), 50)
        self.assertEqual(self.w._denoise_strength_label.text(), "50%")
        self.assertTrue(self.w._denoise_available)
        self.assertTrue(self.w._denoise_button.isEnabled())

    def test_stale_result_discarded(self):
        self.w._denoise_source_id = id(self.w._original_full)
        old = self.w._original_full
        self.w._original_full = sample()  # 模拟推理期间换图
        self.w._on_ai_denoise_finished(sample(), 1.0)
        self.assertEqual(self.w._original_full.size, old.size)
        self.assertIn("图片已变化", self.w.statusBar().currentMessage())

    @unittest.skipUnless(RUN_REAL, "需 AURORAMATE_RUN_DENOISE_TEST=1 开启真实模型推理")
    def test_full_worker_pipeline_and_undo(self):
        before = self.w._current.copy()
        self.w._on_ai_denoise()
        worker = self.w._denoise_worker
        self.assertIsNotNone(worker)
        loop = QEventLoop()
        worker.finishedWithImage.connect(lambda *_: loop.quit())
        worker.failed.connect(lambda *_: loop.quit())
        QTimer.singleShot(120000, loop.quit)
        loop.exec()
        self.app.processEvents()
        self.assertIsNone(self.w._denoise_worker)
        self.assertIn("AI 降噪", self.w._history[-1].label)
        self.assertEqual(self.w._original_full.size, (96, 72))
        self.assertFalse(np.array_equal(np.asarray(before), np.asarray(self.w._current)))
        self.w._undo()
        self.assertNotIn("AI 降噪", self.w._history[self.w._history_index].label)


if __name__ == "__main__":
    unittest.main()
