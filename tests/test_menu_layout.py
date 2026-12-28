"""菜单结构调整测试：HSL 并入调整页，裁剪排在蒙版之前（离屏运行）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtWidgets import QApplication, QGroupBox, QSlider  # noqa: E402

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
        self.assertEqual(tabs, ["调整", "裁剪", "蒙版", "滤镜", "效果", "AI 功能"])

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


if __name__ == "__main__":
    unittest.main()
