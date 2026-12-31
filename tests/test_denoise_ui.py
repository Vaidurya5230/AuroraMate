"""AI 降噪面板与后台线程的离屏端到端测试。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer, QThread, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox  # noqa: E402
from unittest.mock import patch  # noqa: E402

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


class FakeAvailableDenoiser:
    """测试用降噪器：不加载任何模型，只声称可用。"""

    def __init__(self, *args, **kwargs):
        pass

    def available(self):
        return True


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
        # CI 环境没有 onnxruntime/模型文件：假造降噪器可用，避免用例依赖本机 AI 环境
        with patch("ai.denoise_engine.Denoiser", FakeAvailableDenoiser):
            self.w._refresh_ai_availability()
        self.w._refresh_ai_controls()

    def tearDown(self):
        self.w.close()

    def test_denoise_group_replaces_placeholder(self):
        titles = [g.title() for g in self.w.findChildren(QGroupBox)]
        self.assertIn("AI 降噪 · SCUNet", titles)
        self.assertNotIn("AI 降噪", titles)
        self.assertEqual(self.w._denoise_strength.value(), 0)
        self.assertEqual(self.w._denoise_strength_label.text(), "0%（未启用）")
        self.assertTrue(self.w._denoise_available)
        self.assertTrue(self.w._denoise_button.isEnabled())

    def test_click_denoise_defaults_to_50_and_respects_manual_strength(self):
        class FakeWorker(QThread):
            progressChanged = Signal(int, int)
            finishedWithImage = Signal(object, float)
            failed = Signal(str)
            notice = Signal(str)
            captured = []

            def __init__(self, image, strength, parent=None):
                super().__init__(parent)
                FakeWorker.captured.append(strength)

            def run(self):
                pass

        with patch("app.ai_panel.DenoiseWorker", FakeWorker), \
                patch("ai.denoise_engine.Denoiser", FakeAvailableDenoiser):
            self.w._on_ai_denoise()
        self.assertEqual(FakeWorker.captured, [50])
        self.assertEqual(self.w._denoise_strength.value(), 50)
        self.assertEqual(self.w._denoise_strength_label.text(), "50%")
        self.assertIn("50%", self.w.statusBar().currentMessage())

        # 用户手动改过强度后，按手动值执行
        self.w._denoise_worker = None  # 模拟上一次任务已结束
        self.w._denoise_strength.setValue(25)
        with patch("app.ai_panel.DenoiseWorker", FakeWorker), \
                patch("ai.denoise_engine.Denoiser", FakeAvailableDenoiser):
            self.w._on_ai_denoise()
        self.assertEqual(FakeWorker.captured, [50, 25])
        self.assertEqual(self.w._denoise_strength.value(), 25)
        self.w._denoise_worker = None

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
