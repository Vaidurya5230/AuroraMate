"""验证 main_window.py 拆分后的模块边界与向后兼容导出。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import (  # noqa: E402
    ai_panel,
    ai_workers,
    export_mixin,
    history,
    lut_mixin,
    main_window,
    preset_mixin,
    raw_mixin,
)


class ModuleSplitTests(unittest.TestCase):
    def test_main_window_uses_ai_mixin(self):
        self.assertTrue(issubclass(main_window.MainWindow, ai_panel.AIPanelMixin))
        for name in ("_init_ai_state", "_build_ai_page", "_on_ai_upscale", "_on_ai_outpaint"):
            self.assertTrue(hasattr(main_window.MainWindow, name))

    def test_main_window_uses_extracted_mixins(self):
        for mixin in (export_mixin.ExportMixin, raw_mixin.RawMixin,
                      preset_mixin.PresetMixin, lut_mixin.LutMixin):
            self.assertTrue(issubclass(main_window.MainWindow, mixin))
        for name in ("_ask_export_options", "_save_image", "_batch_export", "_unique_path",
                     "_open_raw", "_reprocess_raw", "_apply_preset", "_import_preset",
                     "_load_filter_presets", "_on_refresh_luts"):
            self.assertTrue(hasattr(main_window.MainWindow, name), name)
        # 方法归属：确认确实搬到了对应 mixin，而不是仍留在 main_window
        self.assertIn("_batch_export", export_mixin.ExportMixin.__dict__)
        self.assertIn("_open_raw", raw_mixin.RawMixin.__dict__)
        self.assertIn("_apply_preset", preset_mixin.PresetMixin.__dict__)
        self.assertIn("_get_lut", lut_mixin.LutMixin.__dict__)
        self.assertNotIn("_batch_export", main_window.MainWindow.__dict__)

    def test_reexports_keep_compatibility(self):
        self.assertIs(main_window.HistoryStep, history.HistoryStep)
        self.assertEqual(main_window.MAX_HISTORY_STEPS, history.MAX_HISTORY_STEPS)
        self.assertEqual(main_window.MAX_HISTORY_BYTES, history.MAX_HISTORY_BYTES)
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


class RawOptionUiTest(unittest.TestCase):
    def setUp(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        self.window = main_window.MainWindow()

    def tearDown(self):
        self.window.close()

    def test_demosaic_combo_and_params(self):
        from engine.raw import RawParams
        combo = self.window._raw_demosaic_combo
        self.assertGreaterEqual(combo.count(), 4)
        default = RawParams()
        self.window._set_raw_controls(default)
        self.assertEqual(combo.currentData(), "ahd")
        self.window._set_raw_controls(RawParams(demosaic="dcb"))
        self.assertEqual(combo.currentData(), "dcb")
        self.assertFalse(self.window._raw_equal(default, RawParams(demosaic="dcb")))
        desc = self.window._describe_raw_change(default, RawParams(demosaic="dcb"))
        self.assertIn("去马赛克", desc)


if __name__ == "__main__":
    unittest.main()
