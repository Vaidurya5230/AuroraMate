"""Upright 透视校正（engine 求解/变换 + 裁剪页面板 + 历史/配方/管线）测试。"""

import math
import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine.upright as up  # noqa: E402
from engine.extra import (  # noqa: E402
    describe_extra,
    is_identity_extra,
    normalize_extra,
)
from engine.pipeline import apply_pipeline  # noqa: E402


def make_grid(width=720, height=540):
    img = Image.new("RGB", (width, height), (232, 228, 220))
    draw = ImageDraw.Draw(img)
    for x in range(0, width, 72):
        draw.line([(x, 0), (x, height)], fill=(40, 40, 46), width=4)
    for y in range(0, height, 72):
        draw.line([(0, y), (width, y)], fill=(40, 40, 46), width=4)
    draw.rectangle([90, 60, 230, 160], fill=(170, 60, 50))
    return img


def warp_keystone(img, rotate=0.0, kv=0.0, kh=0.0):
    """按 dest = H(source) 且不做自动缩放地生成“拍歪了”的测试图。"""
    width, height = img.size
    aw, ah, d = up._aspect_half(width, height)
    matrix = up.homography(rotate, kv, kh)
    a = np.array([[1 / d, 0, -width / (2 * d)], [0, 1 / d, -height / (2 * d)], [0, 0, 1]])
    b = np.array([[d, 0, width / 2], [0, d, height / 2], [0, 0, 1]])
    pix = b @ np.linalg.inv(matrix) @ a
    return img.transform(img.size, Image.Transform.PERSPECTIVE,
                         up._pil_coeffs(pix), resample=Image.Resampling.BICUBIC)


class UprightEngineTest(unittest.TestCase):
    def test_normalize_and_identity(self):
        self.assertIsNone(up.normalize_upright(None))
        self.assertIsNone(up.normalize_upright({"rotate": 0, "vertical": 0, "horizontal": 0,
                                                "zoom": 100, "guides": []}))
        p = up.normalize_upright({
            "rotate": 40, "vertical": -3, "horizontal": 3, "zoom": 999,
            "guides": [[0.1, 0.2, 0.1, 0.8], "bad", [0.5, 0.5, 0.5, 0.5],
                       [0, 0, 1, 0], [0, 0, 1, 0.1], [0, 0, 1, 0.2], [0, 0, 1, 0.3]],
        })
        self.assertAlmostEqual(p["rotate"], up.MAX_ROTATE)
        self.assertAlmostEqual(p["vertical"], -up.MAX_KEYSTONE)
        self.assertAlmostEqual(p["horizontal"], up.MAX_KEYSTONE)
        self.assertEqual(p["zoom"], up.MAX_ZOOM)
        self.assertEqual(len(p["guides"]), 4)
        # 只有引导线、系数全 0：仍保留参数（引导模式画线时用），但不算有效变换
        only_guides = up.normalize_upright({"guides": [[0.2, 0.1, 0.2, 0.9]]})
        self.assertIsNotNone(only_guides)
        self.assertFalse(up.has_transform(only_guides))
        self.assertTrue(up.has_transform({"vertical": 0.1}))

    def test_identity_apply_returns_copy(self):
        img = make_grid(120, 90)
        out = up.apply_upright(img, None)
        self.assertEqual(out.size, img.size)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))
        self.assertIsNot(out, img)

    def test_fit_zoom_no_black_borders(self):
        warped = warp_keystone(make_grid(), kv=0.22)
        params = up.normalize_upright({"vertical": -0.22})
        out = up.apply_upright(warped, params)
        arr = np.asarray(out.convert("L"), dtype=np.float32)
        for corner in (arr[:12, :12], arr[:12, -12:], arr[-12:, :12], arr[-12:, -12:]):
            self.assertGreater(float(corner.mean()), 120.0)

    def test_coordinate_roundtrip(self):
        params = up.normalize_upright({"rotate": 3.5, "vertical": 0.12, "horizontal": -0.08,
                                       "zoom": 120, "guides": [[0.2, 0.1, 0.2, 0.9]]})
        width, height = 900, 600
        for x, y in ((0.3, 0.4), (0.7, 0.25), (0.5, 0.8)):
            ox, oy = up.source_to_output_point(params, x, y, width, height)
            bx, by = up.output_to_source_point(params, ox, oy, width, height)
            self.assertAlmostEqual(bx, x, places=6)
            self.assertAlmostEqual(by, y, places=6)

    def test_estimate_level_rotation(self):
        warped = warp_keystone(make_grid(), rotate=-4.0)
        p = up.estimate_upright(warped, "level")
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p["rotate"], 4.0, delta=0.5)
        self.assertEqual(p["vertical"], 0.0)
        self.assertEqual(p["horizontal"], 0.0)

    def test_estimate_vertical_keystone(self):
        warped = warp_keystone(make_grid(), kv=0.2)
        p = up.estimate_upright(warped, "vertical")
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p["vertical"], -0.2, delta=0.03)
        self.assertEqual(p["rotate"], 0.0)

    def test_estimate_auto_full_restores_grid(self):
        warped = warp_keystone(make_grid(), rotate=2.0, kv=0.16, kh=-0.09)
        p = up.estimate_upright(warped, "auto")
        self.assertIsNotNone(p)
        self.assertLess(p["rotate"], 0.0)  # 抵消 +2° 倾斜
        self.assertGreater(p["rotate"], -3.5)
        self.assertLess(p["vertical"], -0.05)  # 抵消 +0.16 梯形
        self.assertGreater(p["horizontal"], 0.02)  # 抵消 -0.09 水平透视
        out = up.apply_upright(warped, p)
        # 校正后的竖线与水平线应该基本竖直/水平：按列/行投影的方差判断不再倾斜
        arr = np.asarray(out.convert("L"), dtype=np.float32)
        h, w = arr.shape
        # 取靠中心的一条竖线：在上 1/4 与下 1/4 的高度找暗线中心，位置应几乎相同
        def dark_center(col_slice, axis):
            profile = (col_slice < 110).astype(np.float32)
            idx = np.arange(profile.shape[axis])
            wsum = profile.sum(axis=axis)
            if wsum.max() <= 0:
                return None
            return idx[np.argmax(wsum)]
        top = arr[int(h * 0.15):int(h * 0.25), :]
        bottom = arr[int(h * 0.75):int(h * 0.85), :]
        col_top = np.where((top < 110).mean(axis=0) > 0.6)[0]
        col_bottom = np.where((bottom < 110).mean(axis=0) > 0.6)[0]
        # 取离中心最近的一组暗线位置比较
        def nearest_center(cols):
            groups = []
            for c in cols:
                if groups and c - groups[-1][-1] <= 2:
                    groups[-1].append(c)
                else:
                    groups.append([c])
            centers = [float(np.mean(g)) for g in groups]
            return min(centers, key=lambda c: abs(c - w / 2)) if centers else None
        ct, cb = nearest_center(col_top), nearest_center(col_bottom)
        self.assertIsNotNone(ct)
        self.assertIsNotNone(cb)
        self.assertLess(abs(ct - cb), 8.0)

    def test_guided_two_vertical_lines(self):
        warped = warp_keystone(make_grid(), kv=0.2)
        width, height = warped.size
        # 原图竖线 xs 经透视后在 warped 图上的两个端点（0~1 坐标）
        matrix = up.homography(0, 0.2, 0)
        _aw, _ah, d = up._aspect_half(width, height)

        def point(xs, ys):
            x = (xs - 0.5) * width / d
            y = (ys - 0.5) * height / d
            ox, oy = up.project(matrix, x, y)
            return ox * d / width + 0.5, oy * d / height + 0.5
        guides = []
        for xs in (0.2, 0.8):
            a = point(xs, 0.35)
            b = point(xs, 0.65)
            guides.append([a[0], a[1], b[0], b[1]])
        params = up.solve_from_guides(guides, (width, height))
        self.assertIsNotNone(params)
        self.assertAlmostEqual(params["vertical"], -0.2, delta=0.03)
        self.assertAlmostEqual(params["rotate"], 0.0, delta=1.5)
        self.assertEqual(len(params["guides"]), 2)

    def test_single_guide_rule_in_solver(self):
        params = up.solve_from_guides([[0.2, 0.2, 0.2, 0.8]], (800, 600))
        self.assertIsNotNone(params)
        self.assertEqual(len(params["guides"]), 1)


class UprightIntegrationTest(unittest.TestCase):
    def test_extra_normalize_and_describe(self):
        base = normalize_extra(None)
        self.assertIsNone(base["upright"])
        self.assertTrue(is_identity_extra(base))
        upright = {"rotate": 2.0, "vertical": -0.1, "horizontal": 0.0, "zoom": 110,
                   "guides": [[0.2, 0.1, 0.2, 0.9]]}
        extra = normalize_extra({"upright": upright})
        self.assertIsNotNone(extra["upright"])
        self.assertFalse(is_identity_extra(extra))
        self.assertIn("透视校正", describe_extra(None, extra))
        self.assertIn("清除透视校正", describe_extra(extra, None))
        changed = normalize_extra({"upright": {**upright, "rotate": 3.0}})
        self.assertIn("透视校正已调整", describe_extra(extra, changed))

    def test_pipeline_applies_upright_first(self):
        img = warp_keystone(make_grid(), kv=0.18)
        upright = up.estimate_upright(img, "vertical")
        params = {"extra": {"upright": upright}}
        out = apply_pipeline(img, params)
        expected = up.apply_upright(img, upright)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(expected)))
        self.assertFalse(np.array_equal(np.asarray(out), np.asarray(img)))

    def test_preset_roundtrip_keeps_upright(self):
        from engine.presets import make_preset, normalize_payload
        upright = {"rotate": 1.5, "vertical": 0.12, "horizontal": -0.05, "zoom": 105,
                   "guides": [[0.2, 0.1, 0.25, 0.9]]}
        extra = normalize_extra({"upright": upright})
        preset = make_preset("透视配方", [0] * 5, [0, 0, 0, 0, 0], [0] * 5, extra=extra)
        loaded = normalize_payload(preset)
        self.assertAlmostEqual(loaded["extra"]["upright"]["vertical"], 0.12)
        self.assertEqual(len(loaded["extra"]["upright"]["guides"]), 1)


class UprightUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        self.grid = warp_keystone(make_grid(720, 540), kv=0.2)
        self.path = os.path.join(self.tmp.name, "grid.png")
        self.grid.save(self.path)
        self.window = None

    def tearDown(self):
        if self.window is not None:
            self.window._dirty = False
            self.window.close()
            self.window.deleteLater()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def _open(self):
        from app.main_window import MainWindow
        self.window = MainWindow()
        self.window.resize(1400, 900)
        self.window.show()
        QApplication.processEvents()
        self.assertTrue(self.window._load_image_path(self.path))
        self.window._tabs.setCurrentIndex(self.window._crop_tab_index)
        QApplication.processEvents()
        return self.window

    def test_upright_panel_controls_exist(self):
        w = self._open()
        self.assertEqual(
            sorted(w._upright_mode_buttons),
            ["auto", "full", "guided", "level", "off", "vertical"],
        )
        self.assertTrue(w._upright_mode_buttons["off"].isChecked())
        self.assertEqual(w._upright_sliders["zoom"].value(), 100)
        self.assertFalse(w._clear_guides_button.isEnabled())
        self.assertIsNone(w._current_upright())

    def test_auto_mode_applies_perspective_and_history(self):
        w = self._open()
        before = np.asarray(w._current).copy()
        w._on_upright_mode("auto")
        QApplication.processEvents()
        cur = w._current_upright()
        self.assertIsNotNone(cur)
        self.assertLess(cur["vertical"], -0.1)
        self.assertEqual(w._history[w._history_index].label, "透视校正：自动")
        self.assertTrue(w._upright_mode_buttons["auto"].isChecked())
        self.assertFalse(np.array_equal(before, np.asarray(w._current)))
        # 关闭后恢复原图
        w._on_upright_mode("off")
        QApplication.processEvents()
        self.assertIsNone(w._current_upright())
        self.assertTrue(np.array_equal(before, np.asarray(w._current)))
        self.assertTrue(w._upright_mode_buttons["off"].isChecked())

    def test_guided_mode_draw_lines_clear_and_undo(self):
        w = self._open()
        w._on_upright_mode("guided")
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "guide")
        self.assertEqual(w._upright_mode, "guided")
        width, height = w._current.size
        matrix = up.homography(0, 0.2, 0)
        d = max(width, height) / 2.0

        def point(xs, ys):
            x = (xs - 0.5) * width / d
            y = (ys - 0.5) * height / d
            ox, oy = up.project(matrix, x, y)
            return ox * d + width / 2.0, oy * d + height / 2.0
        a, b = point(0.2, 0.35), point(0.2, 0.65)
        c, e = point(0.8, 0.35), point(0.8, 0.65)
        w._on_upright_guide_drawn(a[0], a[1], b[0], b[1])
        QApplication.processEvents()
        first = w._current_upright()
        self.assertEqual(len(first["guides"]), 1)
        self.assertEqual(first["vertical"], 0.0)  # 第一条线只显示不校正
        self.assertEqual(len(w._canvas.guides()), 1)
        w._on_upright_guide_drawn(c[0], c[1], e[0], e[1])
        QApplication.processEvents()
        second = w._current_upright()
        self.assertAlmostEqual(second["vertical"], -0.2, delta=0.03)
        self.assertEqual(len(w._canvas.guides()), 2)
        self.assertIn("引导线", w._history[w._history_index].label)
        # 引导线叠加在显示图上应接近竖直
        for gx0, gy0, gx1, gy1 in w._canvas.guides():
            self.assertLess(abs(gx0 - gx1) / width, 0.02)
        # 清除引导线：回到未校正，但仍在引导模式
        w._on_clear_guides()
        QApplication.processEvents()
        self.assertIsNone(w._current_upright())
        self.assertFalse(w._clear_guides_button.isEnabled())
        self.assertEqual(len(w._canvas.guides()), 0)
        self.assertEqual(w._upright_mode, "guided")
        w._undo()
        QApplication.processEvents()
        self.assertEqual(len(w._current_upright()["guides"]), 2)

    def test_manual_slider_updates_and_is_undoable(self):
        w = self._open()
        before = np.asarray(w._current).copy()
        w._upright_sliders["rotate"].setValue(30)  # 3.0°
        QApplication.processEvents()
        cur = w._current_upright()
        self.assertAlmostEqual(cur["rotate"], 3.0)
        self.assertEqual(w._upright_mode, "manual")
        self.assertEqual(w._history[w._history_index].label, "透视校正：手动调整")
        self.assertFalse(np.array_equal(before, np.asarray(w._current)))
        w._undo()
        QApplication.processEvents()
        self.assertIsNone(w._current_upright())
        self.assertTrue(np.array_equal(before, np.asarray(w._current)))

    def test_leaving_crop_tab_returns_to_zoom_tool(self):
        w = self._open()
        w._on_upright_mode("guided")
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "guide")
        w._tabs.setCurrentIndex(w._mask_tab_index)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "zoom")

    def test_rotate_image_resets_upright(self):
        w = self._open()
        w._on_upright_mode("auto")
        QApplication.processEvents()
        self.assertIsNotNone(w._current_upright())
        w._on_image_transform(90, False)
        QApplication.processEvents()
        self.assertIsNone(w._current_upright())
        self.assertTrue(w._upright_mode_buttons["off"].isChecked())
        self.assertEqual(w._canvas.guides(), [])


class UprightCanvasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_guide_drag_emits_signal_and_does_not_touch_mask(self):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from app.canvas import PhotoCanvas

        canvas = PhotoCanvas()
        canvas.resize(800, 600)
        canvas.set_image(make_grid(400, 300))
        canvas.set_tool(PhotoCanvas.TOOL_GUIDE)
        drawn = []
        canvas.guideDrawn.connect(lambda *args: drawn.append(args))
        dx, dy, dw, dh = canvas._display_rect
        iw, ih = canvas._image_size

        def widget_pos(ix, iy):
            return QPointF(dx + ix / iw * dw, dy + iy / ih * dh)

        def send(kind, pos, buttons):
            event = QMouseEvent(kind, pos, Qt.LeftButton, buttons, Qt.NoModifier)
            if kind == QEvent.MouseButtonPress:
                canvas.mousePressEvent(event)
            elif kind == QEvent.MouseMove:
                canvas.mouseMoveEvent(event)
            else:
                canvas.mouseReleaseEvent(event)

        send(QEvent.MouseButtonPress, widget_pos(100, 60), Qt.LeftButton)
        send(QEvent.MouseMove, widget_pos(100, 180), Qt.LeftButton)
        send(QEvent.MouseButtonRelease, widget_pos(100, 240), Qt.LeftButton)
        self.assertEqual(len(drawn), 1)
        x0, y0, x1, y1 = drawn[0]
        self.assertAlmostEqual(x0, 100, delta=2)
        self.assertAlmostEqual(y0, 60, delta=2)
        self.assertAlmostEqual(x1, 100, delta=2)
        self.assertAlmostEqual(y1, 240, delta=2)
        # 引导模式不会误改蒙版
        self.assertIsNone(canvas.mask())
        # 太短的一划不产生引导线
        send(QEvent.MouseButtonPress, widget_pos(100, 60), Qt.LeftButton)
        send(QEvent.MouseButtonRelease, widget_pos(102, 62), Qt.LeftButton)
        self.assertEqual(len(drawn), 1)
        # 叠加显示引导线不报错
        canvas.set_guides([(10, 20, 10, 200)])
        self.assertEqual(len(canvas.guides()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
