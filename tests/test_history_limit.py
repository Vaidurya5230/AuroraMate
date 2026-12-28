"""历史步数上限与全分辨率图像引用回收测试（离屏运行）。"""

import gc
import os
import sys
import unittest
import warnings
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main_window import MAX_HISTORY_STEPS, MainWindow  # noqa: E402


class HistoryLimitTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.window = MainWindow()

    def tearDown(self):
        self.window.close()

    def test_history_capped_and_index_valid(self):
        window = self.window
        for i in range(MAX_HISTORY_STEPS + 25):
            window._snapshot(f"第 {i} 步", force=True)
        self.assertLessEqual(len(window._history), MAX_HISTORY_STEPS)
        self.assertEqual(len(window._history), MAX_HISTORY_STEPS)
        self.assertEqual(window._history_index, len(window._history) - 1)
        self.assertEqual(window._history_list.count(), len(window._history))
        self.assertTrue(window._undo_action.isEnabled())
        self.assertFalse(window._redo_action.isEnabled())
        # 撤销仍可用，且不会越过保留下来的第一步
        window._undo()
        self.assertEqual(window._history_index, MAX_HISTORY_STEPS - 2)
        self.assertTrue(window._redo_action.isEnabled())

    def test_dropped_full_image_can_be_garbage_collected(self):
        window = self.window
        img = Image.new("RGB", (64, 48), (90, 120, 150))
        ref = weakref.ref(img)
        window._original_full = img
        window._original = img
        window._original_fast = img
        window._snapshot("新底图", force=True)
        del img
        window._original_full = None
        window._original = None
        window._original_fast = None
        # 再推进足够多的历史步，把这一步挤出上限
        for i in range(MAX_HISTORY_STEPS + 5):
            window._snapshot(f"推进 {i}", force=True)
        gc.collect()
        self.assertIsNone(ref(), "被淘汰步骤仍持有全分辨率图像引用")

    def test_trim_preserves_current_step_when_undoing_deeply(self):
        window = self.window
        for i in range(MAX_HISTORY_STEPS + 10):
            window._snapshot(f"步 {i}", force=True)
        # 退回到很早的一步，再追加新编辑（会截断 redo 尾部）
        target = 3
        window._history_index = target
        window._apply_state(window._history[target])
        window._snapshot("分支编辑", force=True)
        self.assertLessEqual(len(window._history), MAX_HISTORY_STEPS)
        self.assertEqual(window._history_index, len(window._history) - 1)
        self.assertEqual(window._history[-1].label, "分支编辑")
        self.assertFalse(window._redo_action.isEnabled())
        self.assertTrue(window._undo_action.isEnabled())


if __name__ == "__main__":
    unittest.main()
