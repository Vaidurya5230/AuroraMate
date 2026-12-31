"""历史栈内存字节上限测试（纯函数为主，含主窗口接入）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.history import (  # noqa: E402
    HistoryStep,
    estimate_history_bytes,
    trim_history_by_memory,
)


class FakeImage:
    def __init__(self, w, h, mode="RGB"):
        self.size = (w, h)
        self.mode = mode


class FakeMask:
    def __init__(self, n):
        self.nbytes = n


def make_step(image, label="步", mask=None):
    return HistoryStep((0,) * 8, (0,) * 5, mask, label, (image, None, None))


class HistoryMemoryTest(unittest.TestCase):
    def test_estimate_counts_shared_image_once(self):
        img = FakeImage(100, 50)  # 100*50*3 = 15000
        steps = [make_step(img) for _ in range(4)]
        self.assertEqual(estimate_history_bytes(steps), 15000)

    def test_estimate_counts_distinct_images_and_masks(self):
        a = FakeImage(100, 50)
        b = FakeImage(20, 10, "RGBA")  # 20*10*4 = 800
        steps = [make_step(a, mask=FakeMask(400)), make_step(b)]
        self.assertEqual(estimate_history_bytes(steps), 15000 + 800 + 400)

    def test_trim_by_memory_drops_oldest_keeps_current(self):
        images = [FakeImage(100, 100) for _ in range(5)]  # 每张 30000
        steps = [make_step(img, f"步{i}") for i, img in enumerate(images)]
        current = steps[-1]
        kept, idx, trimmed = trim_history_by_memory(steps, 4, max_bytes=60000)
        self.assertTrue(trimmed)
        self.assertEqual(len(kept), 2)
        self.assertEqual(idx, 1)
        self.assertIs(kept[idx], current, "当前步骤必须保留")

    def test_trim_by_memory_under_budget_is_noop(self):
        img = FakeImage(10, 10)
        steps = [make_step(img) for _ in range(3)]
        kept, idx, trimmed = trim_history_by_memory(steps, 2, max_bytes=10 ** 6)
        self.assertFalse(trimmed)
        self.assertEqual(len(kept), 3)
        self.assertEqual(idx, 2)

    def test_trim_by_memory_at_first_step_drops_redo_tail(self):
        images = [FakeImage(50, 50) for _ in range(4)]  # 7500 each
        steps = [make_step(img) for img in images]
        first = steps[0]
        kept, idx, trimmed = trim_history_by_memory(steps, 0, max_bytes=10000)
        self.assertTrue(trimmed)
        self.assertEqual(idx, 0)
        self.assertIs(kept[0], first)
        self.assertLessEqual(estimate_history_bytes(kept), 10000)

    def test_never_drops_last_remaining_step(self):
        img = FakeImage(1000, 1000)
        steps = [make_step(img)]
        kept, idx, trimmed = trim_history_by_memory(steps, 0, max_bytes=1)
        self.assertFalse(trimmed)
        self.assertEqual(len(kept), 1)

    def test_main_window_trim_history_honors_memory_budget(self):
        from PySide6.QtWidgets import QApplication
        from app.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        window = MainWindow()
        try:
            images = [FakeImage(100, 100) for _ in range(4)]
            window._history = [make_step(img, f"步{i}") for i, img in enumerate(images)]
            window._history_index = len(window._history) - 1
            window._trim_history(limit=40, max_bytes=60000)
            self.assertEqual(len(window._history), 2)
            self.assertEqual(window._history_index, 1)
            self.assertEqual(window._history[-1].label, "步3")
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
