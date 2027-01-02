"""内置镜头库（lensfun）、EXIF 自动匹配、RAW 高光模式修复测试。"""

import os
import sys
import tempfile
import types
import unittest
import warnings
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine.lens_db as lens_db  # noqa: E402
from engine.lens import exif_lens_hint  # noqa: E402


class BuiltinLensLibTest(unittest.TestCase):
    def test_bundled_library_available(self):
        self.assertTrue(lens_db.available())
        names = lens_db.all_lens_names()
        self.assertGreater(len(names), 1000)
        self.assertIn("Canon EF 50mm f/1.8 STM", names)
        self.assertTrue(lens_db.is_builtin_name("Canon EF 50mm f/1.8 STM"))
        self.assertFalse(lens_db.is_builtin_name("不存在的镜头"))

    def test_find_profile_from_rawpy_style_lens_name(self):
        # rawpy 读出的镜头型号不带 "Canon " 前缀，且 EF 与焦段之间没有空格
        profile = lens_db.find_builtin_profile("EF70-200mm f/4L IS USM", 200.0)
        self.assertIsNotNone(profile)
        self.assertEqual(profile["name"], "Canon EF 70-200mm f/4L IS USM")
        self.assertTrue(any(abs(profile[k]) > 1e-6 for k in ("k1", "k2", "k3")))
        self.assertTrue(any(abs(profile[k]) > 1e-6 for k in ("v1", "v2", "v3")))

    def test_focal_length_selects_matching_calibration(self):
        wide = lens_db.find_builtin_profile("EF70-200mm f/4L IS USM", 70.0)
        tele = lens_db.find_builtin_profile("EF70-200mm f/4L IS USM", 200.0)
        self.assertNotAlmostEqual(wide["k1"], tele["k1"], places=3)
        self.assertNotAlmostEqual(wide["v1"], tele["v1"], places=3)

    def test_teleconverter_variant_name_matches_extender_entry(self):
        # 型号里带 "+ 1.4x" 时命中带增倍镜的专属标定；不带时命中基础镜头
        base = lens_db.find_builtin_profile("EF70-200mm f/4L IS USM", 100.0)
        with_tc = lens_db.find_builtin_profile("EF70-200mm f/4L IS USM + 1.4x", 100.0)
        self.assertIsNotNone(with_tc)
        self.assertEqual(base["name"], "Canon EF 70-200mm f/4L IS USM")
        self.assertIn("1.4x", with_tc["name"])
        self.assertTrue(any(abs(with_tc[k]) > 1e-6 for k in ("k1", "k2", "k3", "v1")))

    def test_unknown_lens_or_name_returns_none(self):
        self.assertIsNone(lens_db.find_builtin_profile("", 50.0))
        self.assertIsNone(lens_db.find_builtin_profile("No Such Lens 99mm", 50.0))
        self.assertIsNone(lens_db.profile_for_name("No Such Lens 99mm"))
        self.assertIsNotNone(lens_db.profile_for_name("Canon RF 24-50mm F4.5-6.3 IS STM", 28.0))

    def test_exif_lens_hint_falls_back_to_rawpy_for_raw(self):
        class FakeLens:
            model = "RF24-50mm F4.5-6.3 IS STM"

        class FakeOther:
            focal_length = 35.0
            aperture = 5.6

        class FakeRaw:
            lens = FakeLens()
            other = FakeOther()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        fake_rawpy = types.SimpleNamespace(imread=lambda path: FakeRaw())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dummy.cr3")
            with open(path, "wb") as fh:
                fh.write(b"not a real raw")
            with patch.dict(sys.modules, {"rawpy": fake_rawpy}):
                model, focal = exif_lens_hint(path)
        self.assertEqual(model, "RF24-50mm F4.5-6.3 IS STM")
        self.assertAlmostEqual(focal, 35.0)
        profile = lens_db.find_builtin_profile(model, focal)
        self.assertEqual(profile["name"], "Canon RF 24-50mm F4.5-6.3 IS STM")

    def test_aperture_selects_matching_vignetting_entry(self):
        from engine.lens import exif_lens_info
        # 内置镜头库里 RF24-50 在 28mm 有 f/5 与 f/6.3 两档暗角标定
        wide = lens_db.find_builtin_profile("RF24-50mm F4.5-6.3 IS STM", 28.0, 5.0)
        stopped = lens_db.find_builtin_profile("RF24-50mm F4.5-6.3 IS STM", 28.0, 6.3)
        self.assertAlmostEqual(wide["v1"], -2.1663, places=3)
        self.assertAlmostEqual(stopped["v1"], -0.8205, places=3)
        # 不传光圈时退回最大光圈档（与旧行为一致）
        fallback = lens_db.find_builtin_profile("RF24-50mm F4.5-6.3 IS STM", 28.0)
        self.assertAlmostEqual(fallback["v1"], wide["v1"])
        # 畸形/缺失的 EXIF 信息不应让 exif_lens_info 抛错
        self.assertEqual(exif_lens_info(""), (None, 0.0, 0.0))


class VignetteRobustnessTest(unittest.TestCase):
    def test_vignette_gain_is_capped(self):
        """回归：lensfun 暗角多项式在角落可能接近 0/为负，校正提亮不能超过上限。"""
        from engine.lens import MAX_VIGNETTE_GAIN, apply_lens_correction
        img = Image.new("RGB", (201, 201), (100, 100, 100))
        profile = {"name": "extreme", "k1": 0.0, "v1": -4.0, "v2": 0.0, "v3": 0.0}
        out = apply_lens_correction(img, profile)
        center = out.getpixel((100, 100))[0]
        corner = out.getpixel((0, 0))[0]
        self.assertEqual(center, 100)
        self.assertGreater(corner, 180)
        self.assertLessEqual(corner, int(100 * MAX_VIGNETTE_GAIN) + 2)

    def test_positive_vignette_coefficients_do_not_darken(self):
        from engine.lens import apply_lens_correction
        img = Image.new("RGB", (101, 101), (150, 150, 150))
        profile = {"name": "odd", "k1": 0.0, "v1": 0.8, "v2": 0.3, "v3": 0.1}
        out = apply_lens_correction(img, profile)
        self.assertEqual(out.getpixel((0, 0))[0], 150)


class RawHighlightModeTest(unittest.TestCase):
    def test_load_raw_uses_clip_not_blend(self):
        """回归：LibRaw Blend 会把 CR3 的过曝高光算成纯黑，必须用 Clip。"""
        from engine import raw as rawmod

        recorded = {}

        class FakeHighlightMode:
            Clip = "CLIP"
            Blend = "BLEND"
            Ignore = "IGNORE"
            ReconstructDefault = "RECONSTRUCT"

        class FakeColorSpace:
            ACES = "ACES"
            sRGB = "sRGB"
            raw = "raw"
            XYZ = "XYZ"

        class FakeDemosaic:
            AHD = DCBhmm = "AHD"
            DCB = "DCB"
            AMAZE = "AMAZE"
            VCD = "VCD"
            PPG = "PPG"
            LINEAR = "LINEAR"

        class FakeRaw:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def postprocess(self, **kwargs):
                recorded.update(kwargs)
                arr = np.full((8, 8, 3), 65535, dtype=np.uint16)
                return arr

        fake_rawpy = types.SimpleNamespace(
            imread=lambda path: FakeRaw(),
            ColorSpace=FakeColorSpace,
            HighlightMode=FakeHighlightMode,
            DemosaicAlgorithm=FakeDemosaic,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "dummy.cr3")
            with open(path, "wb") as fh:
                fh.write(b"x")
            with patch.object(rawmod, "rawpy", fake_rawpy):
                img = rawmod.load_raw(path, rawmod.RawParams())
        self.assertEqual(recorded.get("highlight_mode"), FakeHighlightMode.Clip)
        self.assertNotEqual(recorded.get("highlight_mode"), FakeHighlightMode.Blend)
        # 传感器饱和高光应映射为亮白（经 filmic 曲线后约 230+），而不是被算成黑
        r, g, b = img.getpixel((0, 0))
        self.assertGreaterEqual(r, 200)
        self.assertEqual(r, g)
        self.assertEqual(g, b)


class BuiltinLensUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        self.jpg = os.path.join(self.tmp.name, "r8.jpg")
        img = Image.new("RGB", (160, 120), (120, 125, 130))
        arr = np.asarray(img).copy()
        arr[20:40, 20:40] = (220, 220, 220)
        img = Image.fromarray(arr, "RGB")
        exif = img.getexif()
        exif[0xA434] = "RF24-50mm F4.5-6.3 IS STM"
        exif[0x920A] = 28.0
        img.save(self.jpg, exif=exif)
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

    def _new_window(self):
        from app.main_window import MainWindow
        self.window = MainWindow()
        self.window.resize(1280, 800)
        self.window.show()
        QApplication.processEvents()
        return self.window

    def test_open_photo_auto_applies_builtin_profile(self):
        w = self._new_window()
        self.assertIsNotNone(w._lens_combo.count())
        self.assertTrue(w._load_image_path(self.jpg))
        QApplication.processEvents()
        self.assertIsNotNone(w._lens_profile)
        self.assertEqual(w._lens_profile["name"], "Canon RF 24-50mm F4.5-6.3 IS STM")
        self.assertIn("Canon RF 24-50mm", w._lens_name_label.text())
        self.assertEqual(w._lens_combo.currentText(), "Canon RF 24-50mm F4.5-6.3 IS STM")
        # 原始状态这一步就带上自动匹配的镜头参数，撤销/重做不会丢
        self.assertIsNotNone((w._history[0].extra or {}).get("lens"))
        self.assertTrue(w._lens_sliders["distortion"].isEnabled())
        self.assertIn("自动校正", w.statusBar().currentMessage())

    def test_open_photo_without_lens_exif_has_no_lens(self):
        w = self._new_window()
        plain = os.path.join(self.tmp.name, "plain.png")
        Image.new("RGB", (80, 60), (100, 110, 120)).save(plain)
        self.assertTrue(w._load_image_path(plain))
        QApplication.processEvents()
        self.assertIsNone(w._lens_profile)
        self.assertIsNone(w._current_extra()["lens"])
        self.assertEqual(w._lens_combo.currentText(), "")

    def test_manual_builtin_selection_snapshots_and_undo(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.jpg))
        QApplication.processEvents()
        before = w._lens_profile["name"]
        w._apply_builtin_lens("Canon EF 50mm f/1.8 STM")
        QApplication.processEvents()
        self.assertEqual(w._lens_profile["name"], "Canon EF 50mm f/1.8 STM")
        self.assertIn("Canon EF 50mm f/1.8 STM", w._history[w._history_index].label)
        self.assertEqual(w._lens_combo.currentText(), "Canon EF 50mm f/1.8 STM")
        w._undo()
        QApplication.processEvents()
        self.assertEqual(w._lens_profile["name"], before)
        # 清除后回到未启用状态，且点回初始状态能恢复自动匹配结果
        w._on_clear_lens()
        QApplication.processEvents()
        self.assertIsNone(w._lens_profile)
        self.assertEqual(w._lens_combo.currentText(), "")
        w._undo()
        QApplication.processEvents()
        self.assertEqual(w._lens_profile["name"], before)

    def test_apply_unknown_builtin_name_keeps_state(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.jpg))
        QApplication.processEvents()
        before = w._lens_profile["name"]
        w._apply_builtin_lens("No Such Lens 99mm")
        QApplication.processEvents()
        self.assertEqual(w._lens_profile["name"], before)
        self.assertIn("没有", w.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main(verbosity=2)
