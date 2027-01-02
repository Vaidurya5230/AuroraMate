"""菜单结构调整测试：HSL 并入调整页，裁剪排在蒙版之前（离屏运行）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QGroupBox,
    QSlider,
    QSplitter,
    QWidget,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main_window import MainWindow  # noqa: E402


class MenuLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.window = MainWindow()

    def test_tab_order(self):
        tabs = [
            self.window._tabs.tabText(i)
            for i in range(self.window._tabs.count())
        ]
        self.assertEqual(tabs, ["调整", "裁剪", "蒙版", "滤镜", "效果", "修饰", "AI 功能"])

    def test_hsl_is_group_in_adjust_page(self):
        group = self.window._hsl_group
        self.assertIsInstance(group, QGroupBox)
        self.assertEqual(group.title(), "HSL 分区调色")
        self.assertIn(group, self.window._adjust_page.findChildren(QGroupBox))
        self.assertEqual(self.window._hsl_channel_combo.count(), 8)
        self.assertEqual(set(self.window._hsl_sliders), {"h", "s", "l"})
        self.assertEqual(set(self.window._hsl_labels), {"h", "s", "l"})

    def test_basic_group_wraps_adjustment_sliders(self):
        group = self.window._basic_group
        self.assertIsInstance(group, QGroupBox)
        self.assertEqual(group.title(), "基础")
        self.assertIn(group, self.window._adjust_page.findChildren(QGroupBox))
        for slider in self.window._sliders.values():
            self.assertIn(slider, group.findChildren(QSlider))

    def test_hsl_controls_still_update_values(self):
        window = self.window
        window._restore_hsl((0,) * 24)
        window._hsl_channel_combo.setCurrentIndex(0)
        window._hsl_sliders["s"].setValue(35)
        self.assertEqual(window._hsl_values[1], 35)
        self.assertEqual(window._hsl_labels["s"].text(), "35")
        window._hsl_sliders["s"].setValue(0)

    def test_clarity_and_dehaze_follow_sharpness_in_basic_group(self):
        window = self.window
        group = window._basic_group
        # 按滑杆在布局中的出现顺序核对
        sliders = []
        for i in range(group.layout().count()):
            item = group.layout().itemAt(i)
            layout = item.layout() if hasattr(item, "layout") else None
            if layout is None:
                continue
            for j in range(layout.count()):
                w = layout.itemAt(j).widget()
                if isinstance(w, QSlider):
                    sliders.append(w)
        sharpness = window._sliders["sharpness"]
        self.assertIn(sharpness, sliders)
        self.assertIn(window._clarity_slider, sliders)
        self.assertIn(window._dehaze_slider, sliders)
        idx = sliders.index(sharpness)
        self.assertIs(sliders[idx + 1], window._clarity_slider)
        self.assertIs(sliders[idx + 2], window._dehaze_slider)

    def test_right_panel_width_is_resizable_within_bounds(self):
        window = self.window
        window.resize(1280, 800)
        window.show()
        QApplication.processEvents()
        splitter = window._main_splitter
        self.assertIsInstance(splitter, QSplitter)
        self.assertEqual(splitter.count(), 3)
        left = splitter.widget(0)
        right = splitter.widget(2)
        self.assertIsInstance(left, QWidget)
        self.assertIsInstance(right, QWidget)
        # 右栏上下限（卡片收窄后默认宽度更紧凑）
        self.assertEqual(right.minimumWidth(), 280)
        self.assertEqual(right.maximumWidth(), 560)
        # 尝试拉宽/拉窄，实际宽度应落在上下限内且确实发生变化
        splitter.setSizes([290, 300, 431])
        narrow = right.width()
        self.assertGreaterEqual(narrow, 280)
        self.assertLessEqual(narrow, 560)
        splitter.setSizes([290, 300, 650])
        wide = right.width()
        self.assertLessEqual(wide, 560)
        self.assertGreaterEqual(wide, 280)
        self.assertGreater(wide, narrow)
        # 左栏同样可拖动调节，范围 190~360
        self.assertEqual(left.minimumWidth(), 190)
        self.assertEqual(left.maximumWidth(), 360)
        splitter.setSizes([100, 700, 326])
        left_narrow = left.width()
        self.assertGreaterEqual(left_narrow, 190)
        splitter.setSizes([500, 300, 326])
        left_wide = left.width()
        self.assertLessEqual(left_wide, 360)
        self.assertGreater(left_wide, left_narrow)


if __name__ == "__main__":
    unittest.main()
