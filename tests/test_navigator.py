"""导航器小窗与画布联动的离屏测试。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from app.navigator import NavigatorWidget  # noqa: E402


class NavigatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_navigator_clamps_viewport(self):
        nav = NavigatorWidget()
        nav.set_viewport((-0.2, 0.1, 1.4, 0.9))
        self.assertEqual(nav.viewport(), (0.0, 0.1, 1.0, 0.9))

    def test_navigator_emits_center_on_click(self):
        nav = NavigatorWidget()
        nav.set_image(Image.new("RGB", (200, 100), (80, 120, 160)))
        got = []
        nav.navigateRequested.connect(lambda x, y: got.append((x, y)))
        r = nav._thumb_rect
        nav.mousePressEvent(QMouseEvent(
            QEvent.MouseButtonPress, QPointF(r.center().x(), r.center().y()),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
        ))
        self.assertTrue(got)
        self.assertAlmostEqual(got[0][0], 0.5, places=1)
        self.assertAlmostEqual(got[0][1], 0.5, places=1)

    def test_canvas_zoom_updates_viewport_and_navigation(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        img = Image.new("RGB", (600, 400), (70, 110, 150))
        canvas.set_image(img)
        nav = canvas.navigator()
        self.assertIsInstance(nav, NavigatorWidget)
        self.assertFalse(nav.isHidden())
        self.assertAlmostEqual(nav.viewport()[2], 1.0, places=2)

        canvas.zoom_at(2.0)
        vp = nav.viewport()
        self.assertLess(vp[2] - vp[0], 0.9)
        before = canvas._offset
        # 点击导航器右下角，视野应向右下移动（offset 减小）
        r = nav._thumb_rect
        nav.navigateRequested.emit(0.9, 0.9)
        self.assertNotEqual(canvas._offset, before)
        self.assertLessEqual(canvas._offset[0], before[0])

        canvas.set_image(None)
        self.assertIsNone(nav._pixmap)

    def test_main_window_toggle(self):
        w = MainWindow()
        w.resize(1000, 700)
        w.show()
        self.app.processEvents()
        self.assertTrue(w._navigator_toggle.isChecked())
        self.assertTrue(w._canvas.navigator().isVisible())
        w._navigator_toggle.setChecked(False)
        self.assertFalse(w._canvas.navigator().isVisible())
        w._navigator_toggle.setChecked(True)
        self.assertTrue(w._canvas.navigator().isVisible())
        w.close()


if __name__ == "__main__":
    unittest.main()
