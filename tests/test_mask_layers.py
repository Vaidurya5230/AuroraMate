"""多蒙版层与蒙版界面测试（离屏运行）。"""

import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main_window import MainWindow  # noqa: E402
from app.mask_layers import MaskLayer, clone_layers, layers_equal  # noqa: E402
from engine.pipeline import apply_pipeline  # noqa: E402


def identity_params():
    return {
        "adjust": [0, 0, 0, 0, 0],
        "tones": [0, 0, 0, 0, 0],
        "local": [0, 0, 0, 0, 0],
        "filter": None,
        "hsl": [0] * 24,
        "wb_gains": None,
        "effects": [0, 50, 50, 0, 2, 0],
        "extra": None,
    }


class MaskLayerModelTest(unittest.TestCase):
    def test_clone_is_deep_and_equality_checks_all_fields(self):
        mask = np.zeros((4, 4), dtype=np.float32)
        mask[1, 1] = 1.0
        layer = MaskLayer("蒙版 1", mask, (10, 0, 0, 0, 0), True)
        clone = layer.clone()
        self.assertIsNot(clone.mask, layer.mask)
        self.assertTrue(layers_equal([layer], [clone]))
        clone.mask[0, 0] = 0.5
        self.assertFalse(layers_equal([layer], [clone]))
        clone2 = layer.clone()
        clone2.visible = False
        self.assertFalse(layers_equal([layer], [clone2]))
        clone3 = layer.clone()
        clone3.local = (0, 0, 0, 0, 0)
        self.assertFalse(layers_equal([layer], [clone3]))
        clone4 = layer.clone()
        clone4.name = "天空"
        self.assertFalse(layers_equal([layer], [clone4]))
        self.assertEqual(len(clone_layers([layer, layer])), 2)
        self.assertIsInstance(clone_layers([layer])[0].mask, np.ndarray)


class MultiMaskPipelineTest(unittest.TestCase):
    def test_two_layers_adjust_independent_regions(self):
        img = Image.new("RGB", (40, 20), (100, 100, 100))
        left = np.zeros((20, 40), dtype=np.float32)
        left[:, :20] = 1.0
        right = np.zeros((20, 40), dtype=np.float32)
        right[:, 20:] = 1.0
        layers = [
            (left, (60, 0, 0, 0, 0)),    # 左半边提亮
            (right, (-40, 0, 0, 0, 0)),  # 右半边压暗
        ]
        out = np.asarray(apply_pipeline(img, identity_params(), mask_layers=layers))
        self.assertGreater(int(out[:, :20].mean()), 120)
        self.assertLess(int(out[:, 20:].mean()), 90)
        self.assertTrue(np.all(out[:, :20] != out[:, 20:]))

    def test_untouched_region_and_empty_local_layer(self):
        img = Image.new("RGB", (40, 20), (100, 100, 100))
        mask = np.zeros((20, 40), dtype=np.float32)
        mask[5:15, 10:30] = 1.0
        layers = [(mask, (0, 0, 0, 0, 0)), (mask, (50, 0, 0, 0, 0))]
        out = np.asarray(apply_pipeline(img, identity_params(), mask_layers=layers))
        base = np.asarray(img)
        self.assertTrue(np.array_equal(out[:5], base[:5]))
        self.assertTrue(np.array_equal(out[:, :10], base[:, :10]))
        self.assertGreater(int(out[5:15, 10:30].mean()), 120)


class MaskUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.window.resize(1280, 800)
        img = Image.new("RGB", (80, 60), (100, 100, 100))
        self.window._original_full = img
        self.window._original = img.copy()
        self.window._original_fast = img.copy()
        self.window._canvas.set_image(self.window._original)
        self.window._history[0].image_ref = self.window._current_image_ref()
        self.window._render()
        self.window.show()
        QApplication.processEvents()

    def tearDown(self):
        self.window._dirty = False
        self.window.close()
        self.window.deleteLater()

    def test_mask_page_buttons_and_defaults(self):
        w = self.window
        # 关闭按钮已移除，线性/径向改名渐变
        labels = [btn.text() for btn in w._tool_buttons.values()]
        self.assertNotIn("关闭", labels)
        self.assertIn("线性渐变", labels)
        self.assertIn("径向渐变", labels)
        self.assertIn("AI 选区", w._tool_buttons["ai"].text())
        # AI 选区按钮选中时为深色样式
        ai_btn = w._tool_buttons["ai"]
        self.assertTrue(ai_btn.isCheckable())
        self.assertIn(":checked", ai_btn.styleSheet())
        self.assertIn("#2f3640", ai_btn.styleSheet())
        # 默认模式为「蒙版叠加」（原名「加到蒙版」）
        self.assertEqual(w._ai_mode, "add")
        self.assertEqual(w._ai_mode_buttons["add"].text(), "蒙版叠加")
        self.assertFalse(w._ai_mode_buttons["new"].isChecked())
        self.assertTrue(w._ai_mode_buttons["add"].isChecked())
        self.assertFalse(hasattr(w, "_clear_mask_button"))

    def test_painting_without_mask_creates_layer(self):
        w = self.window
        w._canvas.set_mask(np.zeros((60, 80), dtype=np.float32))
        w._on_mask_drag_started()
        self.assertEqual(len(w._mask_layers), 1)
        self.assertEqual(w._active_mask_index, 0)
        w._canvas.mask()[10:20, 10:20] = 1.0
        w._on_mask_changed()
        w._on_mask_drag_finished()
        self.assertIsNotNone(w._mask_layers[0].mask)
        self.assertTrue(np.allclose(w._mask_layers[0].mask[10:20, 10:20], 1.0))
        self.assertEqual(w._mask_list.count(), 1)
        self.assertEqual(w._mask_list.item(0).text(), "蒙版 1")

    def test_new_layers_have_independent_local_and_render(self):
        w = self.window
        w._on_new_mask_clicked()
        layer1 = w._mask_layers[0]
        layer1.mask[0:60, 0:40] = 1.0
        w._local_sliders["brightness"].setValue(60)
        self.assertEqual(layer1.local[0], 60)
        w._on_new_mask_clicked()
        layer2 = w._mask_layers[1]
        self.assertEqual(w._current_local(), (0, 0, 0, 0, 0), "新蒙版局部参数应从 0 开始")
        layer2.mask[0:60, 40:80] = 1.0
        w._local_sliders["brightness"].setValue(-40)
        w._render()
        arr = np.asarray(w._current)
        self.assertGreater(int(arr[:, :40].mean()), 120)
        self.assertLess(int(arr[:, 40:].mean()), 90)
        # 切回第一层时局部滑块恢复它自己的参数
        w._mask_list.setCurrentRow(0)
        QApplication.processEvents()
        self.assertEqual(w._active_mask_index, 0)
        self.assertEqual(w._current_local()[0], 60)
        self.assertEqual(w._mask_list.count(), 2)

    def test_visibility_toggle_excludes_layer_from_render(self):
        w = self.window
        w._on_new_mask_clicked()
        layer = w._mask_layers[0]
        layer.mask[:, :] = 1.0
        w._local_sliders["brightness"].setValue(80)
        w._render()
        bright = int(np.asarray(w._current).mean())
        self.assertGreater(bright, 120)
        item = w._mask_list.item(0)
        item.setCheckState(Qt.Unchecked)
        QApplication.processEvents()
        self.assertFalse(layer.visible)
        w._render()
        dim = int(np.asarray(w._current).mean())
        self.assertLess(dim, 110)
        # 撤销应恢复可见性
        w._undo()
        self.assertTrue(w._mask_layers[0].visible)

    def test_delete_layer_and_undo(self):
        w = self.window
        w._on_new_mask_clicked()
        w._on_new_mask_clicked()
        self.assertEqual(len(w._mask_layers), 2)
        w._on_delete_mask_clicked()
        self.assertEqual(len(w._mask_layers), 1)
        self.assertEqual(w._active_mask_index, 0)
        self.assertEqual(w._mask_list.count(), 1)
        self.assertIn("删除蒙版", w._history[w._history_index].label)
        w._undo()
        self.assertEqual(len(w._mask_layers), 2)

    def test_ai_modes_add_and_new(self):
        w = self.window
        sel1 = np.zeros((60, 80), dtype=np.float32)
        sel1[:30, :40] = 1.0
        w._apply_ai_mask_result(sel1, "add")
        self.assertEqual(len(w._mask_layers), 1)
        sel2 = np.zeros((60, 80), dtype=np.float32)
        sel2[30:, 40:] = 1.0
        w._apply_ai_mask_result(sel2, "add")
        self.assertEqual(len(w._mask_layers), 1)
        self.assertTrue(np.allclose(w._mask_layers[0].mask, np.maximum(sel1, sel2)))
        # 新选区新建一层
        w._apply_ai_mask_result(sel1, "new")
        self.assertEqual(len(w._mask_layers), 2)
        self.assertEqual(w._active_mask_index, 1)
        # 从蒙版减挖掉区域：选中区域与当前蒙版重合时会被挖空
        w._apply_ai_mask_result(sel1, "subtract")
        self.assertEqual(len(w._mask_layers), 2)
        self.assertTrue(np.allclose(w._mask_layers[1].mask, 0.0))
        # 模式名称与默认值
        self.assertEqual(w._ai_mode_buttons["new"].text(), "新选区")
        self.assertEqual(w._ai_mode_buttons["subtract"].text(), "从蒙版减")

    def test_history_restores_all_layers_and_active_index(self):
        w = self.window
        w._on_new_mask_clicked()
        w._mask_layers[0].mask[:, :] = 0.25
        w._on_local_pressed()
        w._local_sliders["brightness"].setValue(30)
        w._on_local_released()
        w._on_new_mask_clicked()
        w._mask_layers[1].mask[:, :] = 0.5
        w._on_local_pressed()
        w._local_sliders["brightness"].setValue(-30)
        w._on_local_released()
        w._render()
        self.assertEqual(len(w._mask_layers), 2)
        w._undo()
        w._undo()  # 回到新建第二层之前
        self.assertEqual(len(w._mask_layers), 1)
        self.assertEqual(w._active_mask_index, 0)
        self.assertEqual(w._current_local()[0], 30)
        self.assertTrue(np.allclose(w._mask_layers[0].mask, 0.25))
        w._redo()
        self.assertEqual(len(w._mask_layers), 2)

    def test_export_helpers_include_all_visible_layers_at_full_resolution(self):
        w = self.window
        full = Image.new("RGB", (160, 120), (100, 100, 100))
        w._original_full = full
        w._on_new_mask_clicked()
        w._mask_layers[0].mask[:] = 1.0
        w._local_sliders["brightness"].setValue(50)
        w._on_new_mask_clicked()
        w._mask_layers[1].mask[:] = 1.0
        w._local_sliders["brightness"].setValue(-30)
        layers = w._full_mask_layers_for(full)
        self.assertEqual(len(layers), 2)
        for mask, local in layers:
            self.assertEqual(mask.shape, (120, 160))
        # 隐藏一层后不再进入导出
        w._mask_layers[1].visible = False
        layers = w._full_mask_layers_for(full)
        self.assertEqual(len(layers), 1)
        self.assertEqual(layers[0][1][0], 50)

    def test_rotate_transforms_all_mask_layers(self):
        w = self.window
        w._on_new_mask_clicked()
        w._mask_layers[0].mask[0, 0] = 1.0
        w._on_new_mask_clicked()
        w._mask_layers[1].mask[0, 0] = 0.5
        w._rotate_right_button.click()
        QApplication.processEvents()
        # 80×60 顺时针 90° → 60×80，左上角 (0,0) 转到右上角 (h-1, 0)
        for layer in w._mask_layers:
            self.assertEqual(layer.mask.shape, (80, 60))
            self.assertGreater(layer.mask[0, -1], 0)
        self.assertEqual(w._canvas.mask().shape, (80, 60))


if __name__ == "__main__":
    unittest.main(verbosity=2)
