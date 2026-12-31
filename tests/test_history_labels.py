"""历史步骤描述的回归测试：显示增量，而不是调整后的最终值。"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.main_window import MainWindow
from engine.raw import RawParams


class HistoryLabelTest(unittest.TestCase):
    def test_global_changes_use_delta_and_units(self):
        old = (0,) * 10
        new = (0, 10, -5, 10, 0, 3, -2, 0, 5, -4)
        self.assertEqual(
            MainWindow._describe_change(old, new),
            "对比度 +10%，饱和度 -5%，色温 +650 K，"
            "黑色 +3%，阴影 -2%，高光 +5%，白色 -4%",
        )

    def test_temperature_label_is_kelvin_delta(self):
        # 从 +20 调到 +30：历史应写 +650K，而不是最终值 +30
        old = (0, 0, 0, 20, 0, 0, 0, 0, 0, 0)
        new = (0, 0, 0, 30, 0, 0, 0, 0, 0, 0)
        self.assertEqual(MainWindow._describe_change(old, new), "色温 +650 K")

    def test_local_changes_use_delta_and_units(self):
        old = (0, 0, 0, 0, 0)
        new = (0, 15, 0, 10, 0)
        self.assertEqual(
            MainWindow._describe_local_change(old, new),
            "局部对比度 +15%，局部色温 +650 K",
        )

    def test_raw_changes_use_delta_and_units(self):
        old = RawParams(exposure=0.2, highlight_recover=0.1, tone_strength=1.0)
        new = RawParams(exposure=0.9, highlight_recover=0.3, tone_strength=0.8)
        self.assertEqual(
            MainWindow._describe_raw_change(old, new),
            "RAW：曝光 +0.7 EV，高光 +20%，胶片曲线 -20%",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
