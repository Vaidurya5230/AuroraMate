"""防误触滑块滚轮行为与「自动色调」分组位置的离屏测试。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QGroupBox,
    QScrollArea,
    QSlider,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.adjust_slider import AdjustSlider  # noqa: E402
from app.main_window import MainWindow  # noqa: E402


def wheel_event(dy=-120):
    return QWheelEvent(
        QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, dy),
        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
    )


def click_event(kind):
    btn = Qt.LeftButton
    buttons = Qt.LeftButton if kind == QEvent.MouseButtonPress else Qt.NoButton
    return QMouseEvent(kind, QPointF(5, 5), btn, buttons, Qt.NoModifier)


class SliderWheelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = MainWindow()
        self.w.resize(1000, 700)
        self.w.show()
        self.app.processEvents()
        self.w._tabs.setCurrentIndex(0)
        self.app.processEvents()
        # 现在「调整」和「效果」页都在 QScrollArea 里，按内容精确取调整页的滚动区
        self.area = next(
            area for area in self.w.findChildren(QScrollArea)
            if area.widget() is self.w._adjust_page
        )
        self.slider = self.w._sliders["brightness"]

    def tearDown(self):
        self.w.close()

    def test_all_sliders_use_adjust_slider(self):
        sliders = self.w.findChildren(QSlider)
        self.assertTrue(sliders)
        for s in sliders:
            self.assertIsInstance(s, AdjustSlider, f"未替换的滑块：{s.objectName()}")

    def test_wheel_requires_click_and_yields_to_scroll_area(self):
        self.area.verticalScrollBar().setValue(100)
        before_value = self.slider.value()
        before_scroll = self.area.verticalScrollBar().value()

        # 未点过滑块：滚轮不改动值，页面正常滚动
        QApplication.sendEvent(self.slider, wheel_event())
        self.app.processEvents()
        self.assertEqual(self.slider.value(), before_value)
        self.assertGreater(self.area.verticalScrollBar().value(), before_scroll)

        # 点击激活后：滚轮调滑块，页面不动
        scroll_now = self.area.verticalScrollBar().value()
        QApplication.sendEvent(self.slider, click_event(QEvent.MouseButtonPress))
        QApplication.sendEvent(self.slider, click_event(QEvent.MouseButtonRelease))
        QApplication.sendEvent(self.slider, wheel_event())
        self.app.processEvents()
        self.assertNotEqual(self.slider.value(), before_value)
        self.assertEqual(self.area.verticalScrollBar().value(), scroll_now)

        # 点击页面其它地方：自动解除激活
        QApplication.sendEvent(self.w._adjust_page, click_event(QEvent.MouseButtonPress))
        QApplication.sendEvent(self.w._adjust_page, click_event(QEvent.MouseButtonRelease))
        value_now = self.slider.value()
        QApplication.sendEvent(self.slider, wheel_event())
        self.app.processEvents()
        self.assertEqual(self.slider.value(), value_now)

    def test_auto_tone_group_between_white_balance_and_basic(self):
        layout = self.w._adjust_page.layout()
        order = []
        for i in range(layout.count()):
            widget = layout.itemAt(i).widget()
            if isinstance(widget, QGroupBox):
                order.append(widget.title())
        self.assertIn("一键白平衡", order)
        self.assertIn("自动色调", order)
        self.assertIn("基础", order)
        self.assertLess(order.index("一键白平衡"), order.index("自动色调"))
        self.assertLess(order.index("自动色调"), order.index("基础"))
        self.assertEqual(self.w._auto_tone_group.title(), "自动色调")


if __name__ == "__main__":
    unittest.main()
