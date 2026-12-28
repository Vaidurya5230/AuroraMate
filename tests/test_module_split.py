"""验证 main_window.py 拆分后的模块边界与向后兼容导出。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import ai_panel, ai_workers, history, main_window  # noqa: E402


class ModuleSplitTests(unittest.TestCase):
    def test_main_window_uses_ai_mixin(self):
        self.assertTrue(issubclass(main_window.MainWindow, ai_panel.AIPanelMixin))
        for name in ("_init_ai_state", "_build_ai_page", "_on_ai_upscale", "_on_ai_outpaint"):
            self.assertTrue(hasattr(main_window.MainWindow, name))

    def test_reexports_keep_compatibility(self):
        self.assertIs(main_window.HistoryStep, history.HistoryStep)
        self.assertEqual(main_window.MAX_HISTORY_STEPS, history.MAX_HISTORY_STEPS)
        self.assertIs(main_window.InpaintWorker, ai_workers.InpaintWorker)
        self.assertIs(main_window.OutpaintWorker, ai_workers.OutpaintWorker)
        self.assertIs(main_window.UpscaleWorker, ai_workers.UpscaleWorker)

    def test_trim_history_pure_function(self):
        steps = [object() for _ in range(10)]
        current = steps[8]
        kept, idx, trimmed = history.trim_history(steps, 8, limit=4)
        self.assertTrue(trimmed)
        self.assertIs(kept, steps)
        self.assertEqual(len(kept), 4)
        self.assertEqual(idx, 2)
        self.assertIs(kept[2], current)

    def test_trim_history_under_limit_noop(self):
        steps = [object() for _ in range(3)]
        kept, idx, trimmed = history.trim_history(steps, 2, limit=40)
        self.assertFalse(trimmed)
        self.assertEqual(len(kept), 3)
        self.assertEqual(idx, 2)


if __name__ == "__main__":
    unittest.main()
