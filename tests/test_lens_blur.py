"""镜头模糊（景深虚化，类 Lightroom Lens Blur）与景深估计测试。"""

import os
import sys
import tempfile
import time
import unittest
import warnings
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine.depth as depth_mod  # noqa: E402
import engine.lens_blur as lb  # noqa: E402
from engine.extra import describe_extra, is_identity_extra, normalize_extra  # noqa: E402
from engine.lens_blur import (  # noqa: E402
    BOKEH_SHAPES,
    apply_lens_blur,
    blur_factor,
    focus_center,
    normalize_lens_blur,
)


def make_scene(width=240, height=160):
    """左半细棋盘、右半渐变的测试图，方便看模糊是否只作用在局部。"""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    xx = np.linspace(0, 1, width, dtype=np.float32)
    yy = np.linspace(0, 1, height, dtype=np.float32)
    grid = ((np.add.outer(np.arange(height), np.arange(width)) // 4) % 2 * 200 + 30).astype(np.uint8)
    arr[..., 0] = grid
    arr[..., 1] = (xx[None, :] * 200 + 20).astype(np.uint8)
    arr[..., 2] = (yy[:, None] * 200 + 20).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(img)
    for cx, cy in ((60, 40), (180, 110), (120, 80)):
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 250, 235))
    return img


class LensBlurParamsTest(unittest.TestCase):
    def test_normalize_disabled(self):
        self.assertIsNone(normalize_lens_blur(None))
        self.assertIsNone(normalize_lens_blur("bad"))
        self.assertIsNone(normalize_lens_blur({"amount": 0}))
        self.assertIsNone(normalize_lens_blur({"amount": -5}))

    def test_normalize_defaults_and_clamping(self):
        spec = normalize_lens_blur({"amount": 77})
        self.assertEqual(spec["amount"], 77)
        self.assertEqual(spec["focus"], 0)
        self.assertEqual(spec["range"], lb.DEFAULT_LENS_BLUR["range"])
        self.assertEqual(spec["highlights"], lb.DEFAULT_LENS_BLUR["highlights"])
        self.assertEqual(spec["bokeh"], "circle")
        self.assertIsNone(spec["focus_point"])

        spec = normalize_lens_blur({
            "amount": 500, "focus": -999, "range": 999, "highlights": -3,
            "bokeh": "star", "focus_point": [1.4, -0.2],
        })
        self.assertEqual(spec["amount"], 100)
        self.assertEqual(spec["focus"], -100)
        self.assertEqual(spec["range"], 100)
        self.assertEqual(spec["highlights"], 0)
        self.assertEqual(spec["bokeh"], "circle")  # 非法形状回落圆形
        self.assertEqual(spec["focus_point"], [1.0, 0.0])

        for shape in BOKEH_SHAPES:
            self.assertEqual(normalize_lens_blur({"amount": 10, "bokeh": shape})["bokeh"], shape)
        self.assertIsNone(normalize_lens_blur({"amount": 10, "focus_point": ["a", 1]})["focus_point"])
        self.assertIsNone(normalize_lens_blur({"amount": 10, "focus_point": [0.5]})["focus_point"])

    def test_focus_center_mapping(self):
        self.assertAlmostEqual(focus_center({"focus": 0}), 0.5)
        self.assertAlmostEqual(focus_center({"focus": 100}), 1.0)
        self.assertAlmostEqual(focus_center({"focus": -100}), 0.0)
        self.assertAlmostEqual(focus_center({"focus": 50}), 0.75)


class LensBlurEngineTest(unittest.TestCase):
    def test_blur_factor_focus_band(self):
        depth = np.linspace(0.0, 1.0, 101, dtype=np.float32)
        params = normalize_lens_blur({"amount": 50, "focus": 0, "range": 40})
        factor = blur_factor(depth, params)
        # 对焦范围内（0.5 ± 0.2 = 0.3~0.7）完全清晰
        in_band = (depth >= 0.3) & (depth <= 0.7)
        self.assertTrue(np.all(factor[in_band] == 0.0))
        # 离焦点越远越模糊，两端达到最大值 1
        self.assertAlmostEqual(float(factor[0]), 1.0, places=3)
        self.assertAlmostEqual(float(factor[-1]), 1.0, places=3)
        self.assertLess(float(factor[15]), float(factor[5]))
        # 范围拉满 100：整幅清晰
        full = blur_factor(depth, normalize_lens_blur({"amount": 50, "range": 100}))
        self.assertLess(float(full.max()), 1e-6)

    def test_identity_cases_return_copy(self):
        img = make_scene()
        out = apply_lens_blur(img, {"amount": 0}, np.zeros((160, 240), np.float32))
        self.assertEqual(out.size, img.size)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))
        self.assertIsNot(out, img)
        out = apply_lens_blur(img, None, None)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))
        # 全部在焦内：不改变任何像素
        depth_center = np.full((160, 240), 0.5, dtype=np.float32)
        params = normalize_lens_blur({"amount": 80, "focus": 0, "range": 60})
        out = apply_lens_blur(img, params, depth_center)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_blur_only_in_defocused_region(self):
        img = make_scene(240, 160)
        # 左半在焦内（depth=0.5），右半远景（depth=0.0）
        depth = np.zeros((160, 240), dtype=np.float32)
        depth[:, :120] = 0.5
        params = normalize_lens_blur({"amount": 80, "focus": 0, "range": 30, "highlights": 0})
        out = apply_lens_blur(img, params, depth)
        a = np.asarray(img, dtype=np.int16)
        b = np.asarray(out, dtype=np.int16)
        # 左侧远离交界处保持原像素
        self.assertTrue(np.array_equal(a[:, :100], b[:, :100]))
        # 右侧明显被模糊（棋盘的高频被抹平）
        diff = np.abs(a[:, 140:] - b[:, 140:]).mean()
        self.assertGreater(float(diff), 5.0)
        # 交界处平滑过渡，没有硬边：中间一条带变化有限
        mid_change = np.abs(b[:, 118:122] - a[:, 118:122]).mean()
        self.assertLess(float(mid_change), 20.0)

    def test_bokeh_shapes_differ_and_kernels_normalized(self):
        img = Image.new("RGB", (160, 120), (12, 10, 8))
        draw = ImageDraw.Draw(img)
        draw.ellipse([70, 50, 78, 58], fill=(255, 250, 235))
        depth = np.ones((120, 160), dtype=np.float32)
        results = {}
        for shape in ("circle", "blade5", "blade6", "blade8"):
            params = normalize_lens_blur({
                "amount": 100, "focus": -100, "range": 0, "highlights": 100, "bokeh": shape,
            })
            results[shape] = np.asarray(apply_lens_blur(img, params, depth), dtype=np.int16)
        self.assertFalse(np.array_equal(results["circle"], results["blade6"]))
        self.assertFalse(np.array_equal(results["blade5"], results["blade8"]))
        circle = lb._kernel("circle", 3.0)
        blade = lb._kernel("blade6", 3.0)
        self.assertAlmostEqual(sum(w for _dy, _dx, w in circle), 1.0, places=6)
        self.assertAlmostEqual(sum(w for _dy, _dx, w in blade), 1.0, places=6)
        self.assertNotEqual(len(circle), len(blade))
        self.assertTrue(any(dy == 0 and dx == 0 for dy, dx, _w in circle))

    def test_highlight_boost_brightens_bokeh(self):
        img = Image.new("RGB", (200, 150), (10, 9, 8))
        ImageDraw.Draw(img).ellipse([95, 70, 104, 79], fill=(255, 250, 235))
        depth = np.ones((150, 200), dtype=np.float32)
        base = normalize_lens_blur({"amount": 90, "focus": -100, "range": 0, "highlights": 0})
        boosted = normalize_lens_blur({
            "amount": 90, "focus": -100, "range": 0, "highlights": 100, "bokeh": "blade6",
        })
        plain = apply_lens_blur(img, base, depth)
        bright = apply_lens_blur(img, boosted, depth)
        self.assertGreater(float(np.asarray(bright).mean()), float(np.asarray(plain).mean()) + 0.3)
        # 高亮光斑区域被提亮
        region = np.asarray(bright, dtype=np.float32).mean(axis=2)[50:100, 75:125]
        plain_region = np.asarray(plain, dtype=np.float32).mean(axis=2)[50:100, 75:125]
        self.assertGreater(float(region.max()), float(plain_region.max()) + 20)

    def test_works_on_small_and_large_images(self):
        for size in ((80, 60), (900, 600)):
            img = make_scene(*size)
            depth = np.tile(np.linspace(0, 1, size[0], dtype=np.float32),
                            (size[1], 1))
            params = normalize_lens_blur({"amount": 60, "range": 20})
            out = apply_lens_blur(img, params, depth)
            self.assertEqual(out.size, size)
            self.assertEqual(out.mode, "RGB")
            arr = np.asarray(out)
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertFalse(np.array_equal(arr, np.asarray(img)))


class DepthModuleTest(unittest.TestCase):
    def test_heuristic_depth_shape_range_and_deterministic(self):
        img = make_scene(320, 200)
        depth = depth_mod.heuristic_depth(img)
        self.assertEqual(depth.shape, (200, 320))
        self.assertEqual(depth.dtype, np.float32)
        self.assertGreaterEqual(float(depth.min()), 0.0)
        self.assertLessEqual(float(depth.max()), 1.0)
        self.assertGreater(float(depth.max() - depth.min()), 0.2)
        self.assertTrue(np.array_equal(depth, depth_mod.heuristic_depth(img)))

    def test_estimate_depth_falls_back_to_heuristic(self):
        img = make_scene(160, 120)
        with patch.object(depth_mod, "ai_available", return_value=False):
            depth, source = depth_mod.estimate_depth(img)
        self.assertEqual(source, "heuristic")
        self.assertTrue(np.array_equal(depth, depth_mod.heuristic_depth(img)))

    def test_estimate_depth_ai_failure_falls_back(self):
        img = make_scene(160, 120)

        class BrokenEstimator:
            def predict(self, _img):
                raise RuntimeError("boom")

        with patch.object(depth_mod, "ai_available", return_value=True), \
                patch.object(depth_mod, "_get_estimator", return_value=BrokenEstimator()):
            depth, source = depth_mod.estimate_depth(img)
        self.assertEqual(source, "heuristic")
        self.assertEqual(depth.shape, (120, 160))

    def test_predict_preprocessing_and_output_shape(self):
        captured = {}

        class FakeSession:
            def run(self, _outputs, feeds):
                arr = feeds["pixel_values"]
                captured["shape"] = arr.shape
                captured["feed_name"] = "pixel_values"
                h, w = arr.shape[2], arr.shape[3]
                # 构造左低右高的“逆深度”输出
                ramp = np.tile(np.linspace(0, 4, w, dtype=np.float32), (h, 1))
                return [ramp[None, :, :]]

        class FakeEstimator(depth_mod.DepthEstimator):
            def _get_session(self):
                return FakeSession()

        img = Image.new("RGB", (900, 300), (120, 120, 120))
        estimator = FakeEstimator()
        depth = estimator.predict(img)
        self.assertEqual(depth.shape, (300, 900))
        self.assertEqual(depth.dtype, np.float32)
        self.assertGreaterEqual(float(depth.min()), 0.0)
        self.assertLessEqual(float(depth.max()), 1.0)
        # 长边 518 且是 14 的倍数；短边按比例取整到 14 的倍数
        batch, channels, h, w = captured["shape"]
        self.assertEqual((batch, channels), (1, 3))
        self.assertEqual(w, 518)
        self.assertEqual(w % 14, 0)
        self.assertEqual(h % 14, 0)
        self.assertLess(h, w)
        # 右半比左半“近”（值更大）
        self.assertGreater(float(depth[:, 700:].mean()), float(depth[:, :200].mean()))

    def test_depth_model_registered_in_installers(self):
        from app import ai_installer
        from tools import setup_ai

        self.assertEqual(depth_mod.MODEL_NAME, "depth_anything_v2_small.onnx")
        for table in (ai_installer.MODELS, setup_ai.MODELS):
            self.assertIn(depth_mod.MODEL_NAME, table)
            spec = table[depth_mod.MODEL_NAME]
            self.assertEqual(len(spec["sha256"]), 64)
            self.assertTrue(any("hf-mirror.com" in url for url in spec["urls"]))
            self.assertTrue(any("huggingface.co" in url for url in spec["urls"]))


class LaneBlurIntegrationTest(unittest.TestCase):
    def test_extra_normalize_and_describe(self):
        base = normalize_extra(None)
        self.assertIsNone(base["lens_blur"])
        self.assertTrue(is_identity_extra(base))
        blur = {"amount": 55, "focus": -20, "range": 30, "highlights": 40,
                "bokeh": "blade6", "focus_point": [0.4, 0.6]}
        extra = normalize_extra({"lens_blur": blur})
        self.assertEqual(extra["lens_blur"]["bokeh"], "blade6")
        self.assertFalse(is_identity_extra(extra))
        self.assertIn("镜头模糊", describe_extra(None, extra))
        self.assertIn("清除镜头模糊", describe_extra(extra, None))
        changed = normalize_extra({"lens_blur": {**blur, "amount": 80}})
        self.assertIn("镜头模糊已调整", describe_extra(extra, changed))

    def test_pipeline_applies_lens_blur_with_given_depth(self):
        from engine.pipeline import apply_pipeline

        img = make_scene(200, 140)
        depth = np.zeros((140, 200), dtype=np.float32)  # 整幅都是远景
        with patch("engine.pipeline.estimate_depth", side_effect=AssertionError("不该现场估算")):
            # 对焦位置 +100 = 对焦在最近处，depth=0 的远景全部失焦
            params = {"extra": {"lens_blur": {"amount": 70, "focus": 100, "range": 0}}}
            out = apply_pipeline(img, params, depth=depth)
        expected = apply_lens_blur(img, normalize_lens_blur(params["extra"]["lens_blur"]), depth)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(expected)))
        self.assertFalse(np.array_equal(np.asarray(out), np.asarray(img)))

    def test_pipeline_estimates_depth_when_not_given(self):
        from engine.pipeline import apply_pipeline

        img = make_scene(120, 90)
        fake_depth = np.ones((90, 120), dtype=np.float32)
        with patch("engine.pipeline.estimate_depth", return_value=(fake_depth, "ai")) as mocked:
            params = {"extra": {"lens_blur": {"amount": 60, "focus": -80, "range": 10}}}
            out = apply_pipeline(img, params)
        mocked.assert_called_once()
        self.assertFalse(np.array_equal(np.asarray(out), np.asarray(img)))

    def test_pipeline_order_vignette_after_blur(self):
        """暗角在镜头模糊之后应用：先模糊再压暗，与单独套用结果一致。"""
        from engine.pipeline import apply_pipeline
        from engine.vignette import apply_vignette_to_image

        img = make_scene(160, 120)
        depth = np.ones((120, 160), dtype=np.float32)
        params = {"effects": [60, 40, 50, 0, 2, 0], "extra": {"lens_blur": {"amount": 50, "focus": -100}}}
        out = apply_pipeline(img, params, depth=depth)
        blurred = apply_lens_blur(img, normalize_lens_blur(params["extra"]["lens_blur"]), depth)
        expected = apply_vignette_to_image(blurred, 60, 40, 50)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(expected)))

    def test_preset_roundtrip_keeps_lens_blur(self):
        from engine.presets import make_preset, normalize_payload

        blur = {"amount": 65, "focus": 15, "range": 25, "highlights": 70,
                "bokeh": "blade7", "focus_point": [0.3, 0.7]}
        preset = make_preset("虚化配方", [0] * 5, [0, 0, 0, 0, 0], [0, 0, 0, 0, 0],
                             extra=normalize_extra({"lens_blur": blur}))
        loaded = normalize_payload(preset)
        self.assertEqual(loaded["extra"]["lens_blur"]["amount"], 65)
        self.assertEqual(loaded["extra"]["lens_blur"]["bokeh"], "blade7")
        self.assertEqual(loaded["extra"]["lens_blur"]["focus_point"], [0.3, 0.7])


class LensBlurUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        self.image_path = os.path.join(self.tmp.name, "scene.png")
        self.scene = make_scene(320, 200)
        self.scene.save(self.image_path)
        self.window = None

    def tearDown(self):
        w = self.window
        if w is not None:
            w._dirty = False
            worker = getattr(w, "_depth_worker", None)
            if worker is not None:
                worker.wait(10000)
            w.close()
            w.deleteLater()
            QApplication.processEvents()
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
        self.assertTrue(self.window._load_image_path(self.image_path))
        self.window._tabs.setCurrentIndex(self.window._effects_tab_index)
        QApplication.processEvents()
        return self.window

    def _inject_depth(self, w, depth=None):
        """给窗口塞一张现成的景深图（避免测试依赖真实推理）。"""
        if depth is None:
            width, height = w._original.size
            ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)
            depth = np.tile(ramp[None, :], (height, 1)).astype(np.float32)  # 左远右近
        w._depth_map = depth
        w._depth_source_image = w._original
        w._depth_geom_sig = w._current_geom_sig()
        w._depth_kind = "ai"
        return depth

    def _wait_depth(self, w, timeout=15.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            QApplication.processEvents()
            worker = getattr(w, "_depth_worker", None)
            if worker is None:
                break
            time.sleep(0.02)
        QApplication.processEvents()

    def test_controls_exist_with_defaults(self):
        w = self._open()
        self.assertEqual(sorted(w._lens_blur_sliders), ["amount", "focus", "highlights", "range"])
        self.assertEqual(w._lens_blur_sliders["amount"].value(), 0)
        self.assertEqual(w._lens_blur_sliders["focus"].value(), 0)
        self.assertEqual(w._lens_blur_sliders["range"].value(), lb.DEFAULT_LENS_BLUR["range"])
        self.assertEqual(
            w._lens_blur_sliders["highlights"].value(), lb.DEFAULT_LENS_BLUR["highlights"]
        )
        shapes = [w._blur_shape_combo.itemData(i) for i in range(w._blur_shape_combo.count())]
        self.assertEqual(shapes, list(BOKEH_SHAPES))
        self.assertIsNone(w._current_lens_blur())
        self.assertIsNone(w._current_extra()["lens_blur"])
        self.assertIn("未启用", w._lens_blur_status_label.text())
        self.assertIsNone(w._canvas.focus_point())
        self.assertFalse(w._focus_pick_button.isChecked())

    def test_enable_runs_async_depth_and_renders(self):
        w = self._open()
        base = np.asarray(w._current).copy()
        fake_depth = np.tile(
            np.linspace(0.0, 1.0, w._original.size[0], dtype=np.float32),
            (w._original.size[1], 1),
        ).astype(np.float32)
        with patch("engine.depth.estimate_depth",
                   return_value=(fake_depth, "ai")) as mocked:
            t0 = time.time()
            w._lens_blur_sliders["amount"].setValue(60)
            QApplication.processEvents()
            # 深度还没好时预览先不等：立刻返回，不阻塞界面
            self.assertLess(time.time() - t0, 2.0)
            # 后台线程可能已经跑完，统一等到结束
            self._wait_depth(w)
        mocked.assert_called()
        self.assertEqual(w._depth_kind, "ai")
        self.assertIsNotNone(w._depth_map)
        self.assertEqual(w._history[w._history_index].label, "镜头模糊")
        self.assertIn("AI 深度模型", w._lens_blur_status_label.text())
        self.assertFalse(np.array_equal(base, np.asarray(w._current)))
        extra = w._current_extra()["lens_blur"]
        self.assertEqual(extra["amount"], 60)
        self.assertIsNone(extra["focus_point"])

    def test_preview_skips_blur_while_depth_pending(self):
        w = self._open()
        with patch.object(w, "_request_depth_async") as request:
            w._lens_blur_sliders["amount"].setValue(50)
            QApplication.processEvents()
        request.assert_called()
        # 深度未就绪：预览按未加模糊渲染，不报错也不阻塞
        self.assertIsNone(w._depth_map)
        self.assertIsNone(w._depth_worker)
        self.assertIn("正在估算景深", w._lens_blur_status_label.text())
        self.assertEqual(w._history[w._history_index].label, "镜头模糊")

    def test_focus_pick_sets_focus_from_depth_and_marker(self):
        w = self._open()
        width, height = w._original.size
        self._inject_depth(w)  # 左远(0) → 右近(1)
        w._focus_pick_button.setChecked(True)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "focus")
        # 点右侧靠边：景深约 0.8 → 对焦位置 +60
        w._on_focus_picked(width * 0.8, height * 0.5)
        QApplication.processEvents()
        self.assertEqual(w._lens_blur_sliders["amount"].value(), 50)  # 自动开启模糊
        self.assertAlmostEqual(w._lens_blur_sliders["focus"].value(), 60, delta=3)
        self.assertEqual(w._lens_blur_focus_point, [0.8, 0.5])
        marker = w._canvas.focus_point()
        self.assertAlmostEqual(marker[0], width * 0.8, delta=1.0)
        self.assertAlmostEqual(marker[1], height * 0.5, delta=1.0)
        extra = w._current_extra()["lens_blur"]
        self.assertEqual(extra["focus_point"], [0.8, 0.5])
        self.assertEqual(w._history[w._history_index].label, "镜头模糊")
        # 再点左侧：对焦位置变成负值，并记一步新历史
        steps_before = len(w._history)
        w._on_focus_picked(width * 0.15, height * 0.5)
        QApplication.processEvents()
        self.assertLess(w._lens_blur_sliders["focus"].value(), -40)
        self.assertGreater(len(w._history), steps_before - 1)
        self.assertEqual(w._lens_blur_focus_point, [0.15, 0.5])

    def test_pending_focus_applied_when_depth_arrives(self):
        w = self._open()
        width, height = w._original.size
        with patch.object(w, "_request_depth_async") as request:
            w._on_focus_picked(width * 0.85, height * 0.5)
            QApplication.processEvents()
        request.assert_called()
        self.assertEqual(w._pending_focus_point, [0.85, 0.5])
        self.assertEqual(w._lens_blur_sliders["amount"].value(), 50)
        self.assertEqual(w._history[w._history_index].label, "镜头模糊")
        # 模拟后台线程完成
        width, height = w._original.size
        fake_depth = np.tile(
            np.linspace(0.0, 1.0, width, dtype=np.float32), (height, 1)
        ).astype(np.float32)
        sig = w._current_geom_sig()
        w._depth_request_image = w._original
        w._depth_request_sig = sig
        w._depth_worker = None
        w._on_depth_ready(fake_depth, "ai", sig)
        QApplication.processEvents()
        self.assertIsNone(w._pending_focus_point)
        self.assertIs(w._depth_map, fake_depth)
        self.assertAlmostEqual(w._lens_blur_sliders["focus"].value(), 70, delta=3)
        # 自动算出的对焦位置写回当前历史步骤，撤销后再重做不会丢
        step_extra = w._history[w._history_index].extra
        self.assertAlmostEqual(step_extra["lens_blur"]["focus"], 70, delta=3)
        self.assertEqual(step_extra["lens_blur"]["focus_point"], [0.85, 0.5])

    def test_depth_visualization_toggle_only_affects_preview(self):
        w = self._open()
        base = np.asarray(w._current).copy()
        depth = self._inject_depth(w)
        w._lens_blur_sliders["amount"].setValue(40)
        QApplication.processEvents()
        self.assertFalse(w._lens_blur_show_depth)
        w._blur_viz_check.setChecked(True)
        QApplication.processEvents()
        self.assertTrue(w._lens_blur_show_depth)
        visual = w._depth_visual_image()
        self.assertIsNotNone(visual)
        self.assertEqual(visual.size, w._original.size)
        self.assertEqual(visual.mode, "RGB")
        # 画布显示的是灰度景深图（三通道相等），而内部调整结果仍是彩色虚化图
        canvas_img = w._canvas._pixmap.toImage()
        c0 = canvas_img.pixelColor(5, 5)
        self.assertEqual(c0.red(), c0.green())
        self.assertEqual(c0.red(), c0.blue())
        self.assertFalse(np.array_equal(base, np.asarray(w._current)))
        self.assertGreater(float(np.asarray(w._current).std()), 5.0)
        w._blur_viz_check.setChecked(False)
        QApplication.processEvents()
        self.assertFalse(w._lens_blur_show_depth)
        self.assertEqual(np.asarray(w._current).shape, base.shape)

    def test_undo_redo_shape_and_clear(self):
        w = self._open()
        self._inject_depth(w)
        w._lens_blur_sliders["amount"].setValue(60)
        QApplication.processEvents()
        w._lens_blur_sliders["highlights"].setValue(80)
        QApplication.processEvents()
        w._blur_shape_combo.setCurrentIndex(w._blur_shape_combo.findData("blade6"))
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens_blur"]["bokeh"], "blade6")
        w._undo()  # 回到改光斑形状之前：高光 80、圆形
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens_blur"]["highlights"], 80)
        self.assertEqual(w._current_extra()["lens_blur"]["bokeh"], "circle")
        w._undo()  # 回到只改模糊量：高光恢复默认
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens_blur"]["highlights"], lb.DEFAULT_LENS_BLUR["highlights"])
        w._redo()
        w._redo()
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens_blur"]["bokeh"], "blade6")
        self.assertEqual(w._lens_blur_sliders["highlights"].value(), 80)
        # 关闭镜头模糊
        w._on_clear_lens_blur()
        QApplication.processEvents()
        self.assertIsNone(w._current_extra()["lens_blur"])
        self.assertEqual(w._lens_blur_sliders["amount"].value(), 0)
        self.assertIsNone(w._canvas.focus_point())
        self.assertEqual(w._history[w._history_index].label, "清除镜头模糊")
        self.assertIn("未启用", w._lens_blur_status_label.text())
        w._undo()
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens_blur"]["amount"], 60)

    def test_setting_modal_view_tool_and_leaving_tab(self):
        w = self._open()
        self._inject_depth(w)
        w._focus_pick_button.setChecked(True)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "focus")
        w._tabs.setCurrentIndex(w._mask_tab_index)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "zoom")
        self.assertFalse(w._focus_pick_button.isChecked())
        # 回到效果页、重新开启取焦后选择蒙版工具也会退出取焦模式
        w._tabs.setCurrentIndex(w._effects_tab_index)
        w._focus_pick_button.setChecked(True)
        QApplication.processEvents()
        self.assertEqual(w._canvas.tool(), "focus")
        w._select_tool("brush")
        QApplication.processEvents()
        self.assertFalse(w._focus_pick_button.isChecked())
        self.assertEqual(w._canvas.tool(), "brush")

    def test_rotate_clears_focus_marker_and_depth_cache(self):
        w = self._open()
        self._inject_depth(w)
        w._lens_blur_sliders["amount"].setValue(50)
        QApplication.processEvents()
        w._on_focus_picked(w._original.size[0] * 0.8, w._original.size[1] * 0.5)
        QApplication.processEvents()
        self.assertIsNotNone(w._canvas.focus_point())
        with patch.object(w, "_request_depth_async"):
            w._on_image_transform(90, False)
            QApplication.processEvents()
        self.assertIsNone(w._canvas.focus_point())
        self.assertIsNone(w._depth_map)
        self.assertIsNone(w._current_extra()["lens_blur"]["focus_point"])
        self.assertEqual(w._current_extra()["lens_blur"]["amount"], 50)

    def test_export_uses_cached_depth_and_falls_back_without_cache(self):
        w = self._open()
        self._inject_depth(w)
        w._lens_blur_sliders["amount"].setValue(50)
        QApplication.processEvents()
        params = w._current_render_params()
        captured = {}
        real_pipeline = __import__("engine.pipeline", fromlist=["apply_pipeline"]).apply_pipeline

        def spy(base, params, lut=None, mask=None, mask_layers=None, depth=None):
            captured["depth"] = depth
            return real_pipeline(base, params, lut=lut, mask=mask, mask_layers=mask_layers,
                                 depth=depth)

        with patch("app.main_window.apply_pipeline", side_effect=spy):
            w._apply_adjustments(w._original_full)
        self.assertIs(captured["depth"], w._depth_map)
        # 清掉缓存后导出：depth=None 交给管线现场估算（离屏测试环境无模型则用简易估算）
        w._depth_map = None
        w._depth_source_image = None
        with patch("app.main_window.apply_pipeline", side_effect=spy), \
                patch("engine.pipeline.estimate_depth",
                      return_value=(np.ones((10, 10), np.float32), "heuristic")) as mocked:
            w._apply_adjustments(w._original_full)
        self.assertIsNone(captured["depth"])
        mocked.assert_called_once()
        self.assertEqual(params["extra"]["lens_blur"]["amount"], 50)


class LensBlurCanvasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_focus_tool_click_emits_and_marker(self):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from app.canvas import PhotoCanvas

        canvas = PhotoCanvas()
        canvas.resize(800, 600)
        canvas.set_image(make_scene(400, 300))
        canvas.set_tool(PhotoCanvas.TOOL_FOCUS)
        picked = []
        canvas.focusPicked.connect(lambda x, y: picked.append((x, y)))
        dx, dy, dw, dh = canvas._display_rect
        iw, ih = canvas._image_size
        target = (137.0, 211.0)
        pos = QPointF(dx + target[0] / iw * dw, dy + target[1] / ih * dh)
        event = QMouseEvent(QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        canvas.mousePressEvent(event)
        self.assertEqual(len(picked), 1)
        self.assertAlmostEqual(picked[0][0], target[0], delta=2.0)
        self.assertAlmostEqual(picked[0][1], target[1], delta=2.0)
        # 取焦模式不触碰蒙版
        self.assertIsNone(canvas.mask())
        # 焦点标记设置/清除
        canvas.set_focus_point(120, 80)
        self.assertEqual(canvas.focus_point(), (120.0, 80.0))
        canvas.set_focus_point(None)
        self.assertIsNone(canvas.focus_point())


if __name__ == "__main__":
    unittest.main(verbosity=2)
