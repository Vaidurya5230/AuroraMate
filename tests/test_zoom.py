"""画布缩放/平移与 AI 单击互不干扰的测试（离屏运行）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from engine.image_io import load_rgb  # noqa: E402


class _FakeWheelEvent:
    """wheelEvent 只用到这几个方法，用轻量假对象避免 Qt 构造参数差异。"""

    def __init__(self, angle, modifiers):
        self._angle = angle
        self._modifiers = modifiers
        self.accepted = False

    def angleDelta(self):
        return QPointF(0, self._angle).toPoint()

    def modifiers(self):
        return self._modifiers

    def position(self):
        return QPointF(400, 300)

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


class ZoomTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _canvas(self, size=(400, 300)):
        canvas = PhotoCanvas()
        canvas.resize(900, 700)
        from PIL import Image
        canvas.set_image(Image.new("RGB", size, (30, 60, 90)))
        return canvas

    @staticmethod
    def _click(canvas, pos):
        press = QMouseEvent(
            QEvent.MouseButtonPress, QPointF(*pos),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        release = QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(*pos),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        canvas.mousePressEvent(press)
        canvas.mouseReleaseEvent(release)

    def test_start_fits_and_zoom_in_enlarges_display(self):
        canvas = self._canvas()
        self.assertAlmostEqual(canvas.zoom(), 1.0)
        base_width = canvas._display_rect[2]
        canvas.zoom_in()
        self.assertGreater(canvas.zoom(), 1.0)
        self.assertGreater(canvas._display_rect[2], base_width)

    def test_wheel_zooms_without_ctrl_and_with_ctrl(self):
        canvas = self._canvas()
        plain = _FakeWheelEvent(120, Qt.NoModifier)
        canvas.wheelEvent(plain)
        self.assertTrue(plain.accepted)
        self.assertGreater(canvas.zoom(), 1.0)
        zoomed = canvas.zoom()
        ctrl = _FakeWheelEvent(-120, Qt.ControlModifier)
        canvas.wheelEvent(ctrl)
        self.assertTrue(ctrl.accepted)
        self.assertLess(canvas.zoom(), zoomed)

    def test_wheel_zooms_in_mask_tools_and_crop_mode(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_BRUSH)
        wheel = _FakeWheelEvent(120, Qt.NoModifier)
        canvas.wheelEvent(wheel)
        self.assertTrue(wheel.accepted)
        self.assertGreater(canvas.zoom(), 1.0)

        canvas.reset_zoom()
        canvas.start_crop((0, 0, 100, 80), (0, 0))
        wheel2 = _FakeWheelEvent(120, Qt.NoModifier)
        canvas.wheelEvent(wheel2)
        self.assertTrue(wheel2.accepted)
        self.assertGreater(canvas.zoom(), 1.0)

    def test_image_mapping_after_zoom_and_pan(self):
        canvas = self._canvas()
        canvas.zoom_at(2.0, QPointF(450, 350))
        canvas.set_tool(PhotoCanvas.TOOL_ZOOM)
        dx, dy, _dw, _dh = canvas._display_rect
        start = QPointF(dx + 50, dy + 50)
        press = QMouseEvent(
            QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
        )
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(dx + 120, dy + 90),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        release = QMouseEvent(
            QEvent.MouseButtonRelease, QPointF(dx + 120, dy + 90),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        canvas.mousePressEvent(press)
        canvas.mouseMoveEvent(move)
        canvas.mouseReleaseEvent(release)

        # 平移后，显示图左上角仍然对应图片左上角
        dx, dy, _dw, _dh = canvas._display_rect
        self.assertEqual(canvas._to_image_pos(QPointF(dx + 2, dy + 2)), (0, 0))

    def test_zoom_mode_click_does_not_trigger_ai_selection(self):
        canvas = self._canvas()
        canvas.zoom_at(2.0)
        clicks = []
        canvas.aiClickRequested.connect(lambda *args: clicks.append(args))

        canvas.set_tool(PhotoCanvas.TOOL_ZOOM)
        self._click(canvas, (450, 350))
        self.assertEqual(clicks, [])

        canvas.set_tool(PhotoCanvas.TOOL_AI)
        self._click(canvas, (450, 350))
        self.assertEqual(len(clicks), 1)

    def test_reset_zoom_returns_to_fit(self):
        canvas = self._canvas()
        canvas.zoom_in()
        canvas.reset_zoom()
        self.assertAlmostEqual(canvas.zoom(), 1.0)

    def test_set_image_preserve_view_keeps_zoom_and_offset(self):
        from PIL import Image
        canvas = self._canvas()
        canvas.zoom_at(2.5, QPointF(450, 350))
        zoom = canvas.zoom()
        offset = canvas._offset
        canvas.set_image(Image.new("RGB", (400, 300), (60, 90, 120)), preserve_view=True)
        self.assertAlmostEqual(canvas.zoom(), zoom)
        self.assertEqual(canvas._offset, offset)
        canvas.set_image(Image.new("RGB", (400, 300), (60, 90, 120)))
        self.assertAlmostEqual(canvas.zoom(), 1.0)

    def test_adjustment_render_preserves_zoom(self):
        from PIL import Image
        from app.main_window import MainWindow
        window = MainWindow()
        try:
            img = Image.new("RGB", (80, 60), (100, 120, 140))
            window._original_full = img
            window._original = img.copy()
            window._original_fast = img.copy()
            window._canvas.set_image(window._original)
            window._render()
            window._canvas.zoom_at(2.5, QPointF(450, 350))
            zoom = window._canvas.zoom()
            offset = window._canvas._offset
            window._local_sliders["brightness"].setValue(30)
            window._render()
            self.assertAlmostEqual(window._canvas.zoom(), zoom, msg="调整参数后不应弹回适应窗口")
            self.assertEqual(window._canvas._offset, offset)
            self.assertGreater(zoom, 2.0)
        finally:
            window._dirty = False
            window.close()


if __name__ == "__main__":
    unittest.main()
