"""放大检视（ROI 全分辨率渲染）与画布细节层测试（离屏运行）。"""

import os
import sys
import tempfile
import time
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from engine import pipeline as P  # noqa: E402
from engine.extra import DEFAULT_EXTRA  # noqa: E402
from engine.lens import apply_lens_correction  # noqa: E402
from engine.lens_db import find_builtin_profile  # noqa: E402
from engine.roi import apply_geometry_region  # noqa: E402
from engine.upright import apply_upright  # noqa: E402


def make_photo(width=640, height=480, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.stack([
        xx * 255.0 / max(1, width - 1),
        yy * 255.0 / max(1, height - 1),
        (xx + yy) * 255.0 / max(1, width + height - 2),
    ], axis=2).astype(np.int16)
    arr = arr + rng.integers(-12, 13, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def max_diff(a, b):
    da = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))
    return int(da.max()), float(da.mean())


class GeometryRegionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_photo()
        cls.lens = find_builtin_profile("Canon RF 24-50mm F4.5-6.3 IS STM", 28.0, 5.0)
        cls.upright = {"rotate": 1.5, "vertical": 0.02, "horizontal": 0.01, "zoom": 102}

    def test_lens_region_matches_full_crop_exactly(self):
        full = apply_lens_correction(self.img, self.lens)
        for box in [(150, 100, 470, 360), (0, 0, 180, 140), (460, 340, 640, 480)]:
            region = apply_geometry_region(self.img, self.lens, None, box)
            self.assertEqual(region.size, (box[2] - box[0], box[3] - box[1]))
            diff, mean = max_diff(full.crop(box), region)
            self.assertEqual(diff, 0, msg=f"镜头校正区域与整图裁剪不一致 box={box}")

    def test_upright_region_matches_full_crop_exactly(self):
        full = apply_upright(self.img, self.upright)
        for box in [(150, 100, 470, 360), (0, 0, 180, 140), (460, 340, 640, 480)]:
            region = apply_geometry_region(self.img, None, self.upright, box)
            diff, _mean = max_diff(full.crop(box), region)
            self.assertEqual(diff, 0, msg=f"Upright 区域与整图裁剪不一致 box={box}")

    def test_lens_plus_upright_region_matches_full_crop(self):
        full = apply_upright(apply_lens_correction(self.img, self.lens), self.upright)
        box = (150, 100, 470, 360)
        region = apply_geometry_region(self.img, self.lens, self.upright, box)
        diff, mean = max_diff(full.crop(box), region)
        self.assertLessEqual(mean, 0.05)
        self.assertLessEqual(diff, 2)

    def test_scaled_region_matches_downscaled_full(self):
        full = apply_upright(apply_lens_correction(self.img, self.lens), self.upright)
        box = (120, 90, 500, 400)
        for scale in (0.5, 0.3):
            region = apply_geometry_region(self.img, self.lens, self.upright, box, scale=scale)
            expected = full.crop(box).resize(region.size, Image.LANCZOS)
            _diff, mean = max_diff(expected, region)
            self.assertLess(mean, 4.0, msg=f"scale={scale} 与整图缩小结果偏差过大")
            self.assertEqual(region.size[0], round((box[2] - box[0]) * scale))


class PipelineContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = make_photo(520, 390, seed=3)

    def _params(self):
        return {
            "adjust": [20, 15, 8, 6, 0],
            "tones": [0, 0, 0, 0, 0],
            "hsl": [0] * 24,
            "wb_gains": [1.02, 1.0, 0.97],
            "local": [0] * 5,
            "filter": None,
            "effects": [45, 60, 40, 30, 3, 30],
            "extra": dict(DEFAULT_EXTRA),
        }

    def test_pixelwise_vignette_grain_context_matches_full(self):
        W, H = self.img.size
        box = (110, 70, 430, 330)
        full = P.apply_pipeline(self.img, self._params())
        region = P.apply_pipeline(
            self.img.crop(box), self._params(),
            context={"offset": (box[0], box[1]), "full_size": (W, H), "scale": 1.0},
        )
        diff, mean = max_diff(full.crop(box), region)
        self.assertLessEqual(diff, 1, msg="局部区域渲染与整图渲染不一致")
        self.assertLess(mean, 0.1)

    def test_scaled_context_matches_downscaled_full(self):
        W, H = self.img.size
        box = (110, 70, 450, 340)
        scale = 0.5
        full = P.apply_pipeline(self.img, self._params())
        region = apply_geometry_region(self.img, None, None, box, scale=scale)
        out = P.apply_pipeline(
            region, self._params(),
            context={
                "offset": (box[0] * scale, box[1] * scale),
                "full_size": (W * scale, H * scale),
                "scale": scale,
            },
        )
        expected = full.crop(box).resize(out.size, Image.LANCZOS)
        _diff, mean = max_diff(expected, out)
        self.assertLess(mean, 2.5)

    def test_roi_context_skips_lens_blur(self):
        params = self._params()
        params["extra"] = dict(DEFAULT_EXTRA)
        params["extra"]["lens_blur"] = {
            "amount": 40, "focus": 0, "range": 35, "highlights": 30,
            "bokeh": "circle", "focus_point": None,
        }
        img = self.img
        box = (100, 60, 300, 220)
        # 局部区域渲染不做镜头模糊（避免景深尺度不一致），不应抛异常
        out = P.apply_pipeline(
            img.crop(box), params,
            context={"offset": (box[0], box[1]), "full_size": img.size, "scale": 1.0},
        )
        self.assertEqual(out.size, img.crop(box).size)


class CanvasDetailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_zoom_actual_uses_full_resolution_size(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (400, 300), (30, 60, 90)))
        canvas.set_source_full_size((1600, 1200))
        self.assertAlmostEqual(canvas.zoom(), 1.0)
        canvas.zoom_actual()
        # 1:1 相对原图：屏幕逻辑宽度应为原图宽度 / dpr（离屏 dpr=1）
        self.assertGreater(canvas.zoom(), 1.5)
        self.assertEqual(canvas._display_rect[2], 1600)
        canvas.reset_zoom()
        self.assertAlmostEqual(canvas.zoom(), 1.0)

    def test_visible_image_rect_only_when_zoomed(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (800, 600), (30, 60, 90)))
        self.assertIsNone(canvas.visible_image_rect())
        canvas.zoom_at(4.0)
        rect = canvas.visible_image_rect()
        self.assertIsNotNone(rect)
        x0, y0, x1, y1 = rect
        self.assertGreater(x1 - x0, 0)
        self.assertLess(x1 - x0, 800)
        self.assertGreaterEqual(x0, 0.0)
        self.assertLessEqual(x1, 800.0)
        expanded = canvas.visible_image_rect(margin=0.2)
        self.assertGreater(expanded[2] - expanded[0], x1 - x0)

    def test_detail_layer_draws_over_preview_and_clears(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (800, 600), (0, 0, 255)))  # 预览全蓝
        canvas.zoom_at(4.0)
        rect = canvas.visible_image_rect()
        # 细节层画成红色，覆盖预览可见区域
        canvas.set_detail_image(Image.new("RGB", (200, 150), (255, 0, 0)), rect)
        self.app.processEvents()
        img = canvas.grab().toImage()
        c = img.pixelColor(img.width() // 2, img.height() // 2)
        self.assertGreater(c.red(), 200, msg="细节层应覆盖在底图上方显示")
        self.assertLess(c.blue(), 60)
        canvas.clear_detail_image()
        self.app.processEvents()
        img2 = canvas.grab().toImage()
        c2 = img2.pixelColor(img2.width() // 2, img2.height() // 2)
        self.assertLess(c2.red(), 60)
        self.assertGreater(c2.blue(), 150)

    def test_wheel_zoom_stops_at_20000_percent(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (800, 600), (30, 60, 90)))
        # 反复放大到上限：相对原图像素最大 20000%（1 像素显示成 200 像素）
        for _ in range(200):
            canvas.zoom_at(1.5)
        dpr = float(canvas.devicePixelRatioF() or 1.0)
        percent = canvas._display_rect[2] * dpr / 800.0 * 100.0
        self.assertLessEqual(percent, 20000.5, "最大放大不应超过 20000%")
        self.assertGreater(percent, 19900.0, "应能放大到接近 20000% 的上限")
        zoom_at_cap = canvas.zoom()
        canvas.zoom_at(10.0)
        self.assertAlmostEqual(canvas.zoom(), zoom_at_cap, places=4)
        canvas.reset_zoom()
        self.assertAlmostEqual(canvas.zoom(), 1.0)

    def test_zoom_limit_tracks_full_resolution_size(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (800, 600), (30, 60, 90)))
        canvas.set_source_full_size((4000, 3000))
        fit_w = canvas._display_rect[2]
        limit = canvas.zoom_limit()
        # 上限按原图宽度换算：放大后屏幕宽度 = 原图宽 × 200 倍
        self.assertAlmostEqual(fit_w * limit / 4000.0, 200.0, places=3)

    def test_set_image_clears_detail_layer(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        canvas.set_image(Image.new("RGB", (800, 600), (0, 0, 255)))
        canvas.zoom_at(4.0)
        canvas.set_detail_image(Image.new("RGB", (100, 75), (255, 0, 0)),
                                canvas.visible_image_rect())
        self.assertIsNotNone(canvas._detail_pixmap)
        canvas.set_image(Image.new("RGB", (800, 600), (0, 0, 255)), preserve_view=True)
        self.assertIsNone(canvas._detail_pixmap)


class MainWindowDetailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = os.path.join(self.tmp.name, "s.ini")
        self.path = os.path.join(self.tmp.name, "big.png")
        # 2000×1500：长边超过 1400，预览会缩小，走大图异步路径
        self.photo = make_photo(2000, 1500, seed=7)
        self.photo.save(self.path)
        from app.main_window import MainWindow
        self.w = MainWindow()
        self.w.resize(1280, 760)
        self.w.show()
        self.app.processEvents()
        self.assertTrue(self.w._load_image_path(self.path))
        self._wait(lambda: self.w._preview_worker is None and self.w._preview_pending is None)

    def tearDown(self):
        self.w._dirty = False
        self.w.close()
        self.app.processEvents()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def _wait(self, predicate, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.005)
        return False

    def _wait_detail(self):
        return self._wait(lambda: (
            self.w._detail_worker is None
            and self.w._detail_pending is None
            and not self.w._detail_timer.isActive()
            and self.w._canvas._detail_pixmap is not None
            and self.w._detail_last_key is not None
        ))

    def test_big_image_uses_async_preview_and_matches_sync(self):
        self.assertIsNotNone(self.w._current)
        self.assertEqual(self.w._current.size, self.w._original.size)
        # 调一个参数，异步渲染后再和同步管线结果对比
        self.w._sliders["brightness"].setValue(30)
        self.w._render()
        self.assertTrue(self._wait(lambda: (
            self.w._preview_worker is None and self.w._preview_pending is None
        )))
        self.app.processEvents()
        self.assertIsNotNone(self.w._current)
        expected = self.w._apply_adjustments(self.w._original, preview=True)
        diff, _mean = max_diff(expected, self.w._current)
        self.assertLessEqual(diff, 1, msg="异步预览结果应与同步渲染一致")

    def test_zoomed_view_renders_full_resolution_detail(self):
        w = self.w
        w._sliders["brightness"].setValue(25)
        w._render()
        self.assertTrue(self._wait(lambda: (
            w._preview_worker is None and w._preview_pending is None
        )))
        w._restore_effects((30, 50, 50, 15, 2, 20))
        w._render()
        self.assertTrue(self._wait(lambda: (
            w._preview_worker is None and w._preview_pending is None
        )))
        w._canvas.zoom_actual()
        self.assertTrue(self._wait_detail(), msg="放大后应生成高分辨率细节层")
        pm = w._canvas._detail_pixmap
        self.assertIsNotNone(pm)
        self.assertGreater(pm.width(), 0)
        sr = w._canvas._detail_src_rect
        self.assertIsNotNone(sr)
        # 细节层应与全分辨率导出同一区域一致（均含暗角/颗粒/亮度）
        full = w._apply_adjustments(w._original_full)
        fw, fh = w._original_full.size
        pw, ph = w._original.size
        box = (
            int(round(sr[0] * fw / pw)), int(round(sr[1] * fh / ph)),
            int(round(sr[2] * fw / pw)), int(round(sr[3] * fh / ph)),
        )
        expected = full.crop(box).resize((pm.width(), pm.height()), Image.LANCZOS)
        qimg = pm.toImage().convertToFormat(QImage.Format_RGB888)
        row = qimg.bytesPerLine()
        raw = np.frombuffer(bytes(qimg.constBits()), dtype=np.uint8).reshape(
            qimg.height(), row
        )[:, :qimg.width() * 3].reshape(qimg.height(), qimg.width(), 3)
        detail = Image.fromarray(raw, "RGB")
        diff, mean = max_diff(expected, detail)
        self.assertLess(mean, 1.5, msg="细节层应与全分辨率导出一致")
        self.assertLessEqual(diff, 16)

        # 恢复适应窗口后细节层应被清除
        w._canvas.reset_zoom()
        self.app.processEvents()
        self.assertIsNone(w._canvas._detail_pixmap)

    def test_compare_buttons_live_between_navigator_and_history(self):
        w = self.w
        lw = w._left_widget
        buttons = [w._reset_button, w._compare_button, w._split_button]
        for btn in buttons:
            self.assertIs(btn.parentWidget(), lw, "原图对比/重置按钮应移到左侧栏")
        nav = w._nav_widget
        nav_bottom = nav.mapTo(lw, nav.rect().bottomLeft()).y()
        tops = [b.mapTo(lw, b.rect().topLeft()).y() for b in buttons]
        hist_top = w._history_list.mapTo(lw, w._history_list.rect().topLeft()).y()
        self.assertGreater(tops[0], nav_bottom, "按钮组应在导航器下方")
        self.assertEqual(tops, sorted(tops), "按钮应从上到下排列")
        self.assertLess(tops[-1], hist_top, "按钮组应在历史记录上方")

    def test_changing_adjustment_clears_stale_detail(self):
        w = self.w
        w._canvas.zoom_actual()
        self.assertTrue(self._wait_detail())
        self.assertIsNotNone(w._canvas._detail_pixmap)
        w._sliders["contrast"].setValue(20)
        w._render()  # 参数变化立即撤掉旧细节层
        self.assertIsNone(w._canvas._detail_pixmap)
        self.assertTrue(self._wait(lambda: (
            w._preview_worker is None and w._preview_pending is None
        )))
        self.assertTrue(self._wait_detail(), msg="新预览完成后应重新渲染细节层")


if __name__ == "__main__":
    unittest.main(verbosity=2)
