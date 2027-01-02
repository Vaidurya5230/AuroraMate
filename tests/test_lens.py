"""镜头校正（.lcp / lensfun .xml 导入、畸变与暗角校正）测试。"""

import os
import sys
import tempfile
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

from engine.extra import describe_extra, is_identity_extra, normalize_extra  # noqa: E402
from engine.lens import (  # noqa: E402
    apply_lens_correction,
    lens_summary,
    normalize_lens,
    parse_profile,
)
from engine.pipeline import apply_pipeline  # noqa: E402

LCP_XML = """<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:stCamera="http://ns.adobe.com/camera-raw-settings/1.0/"
    stCamera:Lens="EF-S18-55mm f/3.5-5.6 IS II"
    stCamera:Camera="Canon EOS 600D">
   <stCamera:PerspectiveModel>
    <rdf:Description
       stCamera:FocalLength="18"
       stCamera:SensorFormatFactor="1.6"
       stCamera:RadialDistortionCoefficient1="-0.1234"
       stCamera:RadialDistortionCoefficient2="0.0567"
       stCamera:RadialDistortionCoefficient3="-0.0089"/>
   </stCamera:PerspectiveModel>
   <stCamera:VignetteModel>
    <rdf:Description
       stCamera:VignetteCoefficient1="-0.45"
       stCamera:VignetteCoefficient2="0.12"
       stCamera:VignetteCoefficient3="-0.03"/>
   </stCamera:VignetteModel>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""

LENSFUN_XML = """<?xml version="1.0" encoding="utf-8"?>
<lens>
  <model>Lensfun Test 24mm</model>
  <distortion model="poly3" focal="24" k1="-0.21" k2="0.05" k3="-0.01"/>
  <vignetting model="pa" focal="24" aperture="2.8" distance="10" k1="-0.6" k2="0.2" k3="-0.05"/>
</lens>"""


LENSFUN_DB_XML = """<?xml version="1.0" encoding="utf-8"?>
<lensdatabase version="2">
  <lens>
    <maker>Canon</maker>
    <model>Canon EF-S 10-22mm f/3.5-4.5 USM</model>
    <mount>Canon EF-S</mount>
    <cropfactor>1.613</cropfactor>
    <calibration>
      <distortion model="ptlens" focal="10" a="0.01986" b="-0.06874" c="0.05166"/>
      <distortion model="ptlens" focal="12" a="0.0077" b="-0.03199" c="0.02557"/>
      <tca model="poly3" focal="10" br="-0.0000025" vr="1.0003211"/>
      <vignetting model="pa" focal="10" aperture="3.5" distance="10" k1="-2.1271" k2="2.6641" k3="-1.2836"/>
      <vignetting model="pa" focal="10" aperture="3.5" distance="1000" k1="-2.1271" k2="2.6641" k3="-1.2836"/>
      <vignetting model="pa" focal="10" aperture="4" distance="10" k1="-0.6724" k2="0.0578" k3="0.0247"/>
      <vignetting model="pa" focal="12" aperture="4.5" distance="10" k1="-0.7341" k2="0.4150" k3="-0.2096"/>
      <vignetting model="pa" focal="22" aperture="4.5" distance="1000" k1="-0.5" k2="0.1" k3="-0.02"/>
    </calibration>
  </lens>
  <lens>
    <maker>Canon</maker>
    <model>Canon EF 16-35mm f/2.8L USM</model>
    <mount>Canon EF</mount>
    <cropfactor>1</cropfactor>
    <calibration>
      <distortion model="ptlens" focal="16" a="0.01687424" b="-0.03208409" c="-0.028794159"/>
      <distortion model="ptlens" focal="35" a="0.0070163863" b="-0.010468312" c="0.0030782963"/>
      <vignetting model="pa" focal="16" aperture="2.8" distance="1000" k1="-0.3176" k2="-0.9708" k3="0.4369"/>
    </calibration>
  </lens>
</lensdatabase>"""

# 由 ptlens a/b/c 最小二乘拟合到本程序的 k1/k2/k3 模型的结果
EXPECT_16_35_16MM = (-0.1158, 0.1452, -0.0753)
EXPECT_16_35_35MM = (0.0007, -0.0060, 0.0052)


class ProfileParseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def test_parse_lcp_distortion_and_vignette(self):
        path = self._write("test.lcp", LCP_XML)
        profile = parse_profile(path)
        self.assertEqual(profile["name"], "EF-S18-55mm f/3.5-5.6 IS II")
        self.assertEqual(profile["camera"], "Canon EOS 600D")
        self.assertAlmostEqual(profile["k1"], -0.1234)
        self.assertAlmostEqual(profile["k2"], 0.0567)
        self.assertAlmostEqual(profile["k3"], -0.0089)
        self.assertAlmostEqual(profile["v1"], -0.45)
        self.assertAlmostEqual(profile["v2"], 0.12)
        self.assertAlmostEqual(profile["v3"], -0.03)
        self.assertAlmostEqual(profile["focal_length"], 18.0)
        self.assertAlmostEqual(profile["crop_factor"], 1.6)
        self.assertEqual(profile["distortion_strength"], 100)
        self.assertEqual(profile["vignette_strength"], 100)

    def test_parse_lcp_nested_xml_string_attributes(self):
        # 有些 LCP 把 PerspectiveModel 整段 XML 放在属性值里（转义后）
        nested = (
            "&lt;rdf:Description stCamera:FocalLength=&quot;35&quot; "
            "stCamera:RadialDistortionCoefficient1=&quot;0.08&quot; "
            "stCamera:RadialDistortionCoefficient2=&quot;-0.02&quot;/&gt;"
        )
        xml = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:stCamera="http://ns.adobe.com/camera-raw-settings/1.0/">'
            '<rdf:RDF><rdf:Description stCamera:Lens="Nested Lens" '
            f'stCamera:PerspectiveModel="{nested}"/></rdf:RDF></x:xmpmeta>'
        )
        path = self._write("nested.lcp", xml)
        profile = parse_profile(path)
        self.assertEqual(profile["name"], "Nested Lens")
        self.assertAlmostEqual(profile["k1"], 0.08)
        self.assertAlmostEqual(profile["k2"], -0.02)
        self.assertAlmostEqual(profile["focal_length"], 35.0)

    def test_parse_lensfun_xml(self):
        path = self._write("lensfun.xml", LENSFUN_XML)
        profile = parse_profile(path)
        self.assertEqual(profile["name"], "Lensfun Test 24mm")
        self.assertAlmostEqual(profile["k1"], -0.21)
        self.assertAlmostEqual(profile["k2"], 0.05)
        self.assertAlmostEqual(profile["v1"], -0.6)
        self.assertAlmostEqual(profile["v2"], 0.2)
        # lensfun 用画面角点归一化，不用焦距像素归一化
        self.assertEqual(profile["focal_length"], 0.0)

    def test_parse_real_lensfun_database_multi_lens(self):
        from engine.lens import LensSelectionRequired
        path = self._write("slr-canon.xml", LENSFUN_DB_XML)
        with self.assertRaises(LensSelectionRequired) as ctx:
            parse_profile(path)
        self.assertEqual(len(ctx.exception.names), 2)
        self.assertIn("Canon EF 16-35mm f/2.8L USM", ctx.exception.names)

        profile = parse_profile(path, lens_name="Canon EF 16-35mm f/2.8L USM")
        self.assertEqual(profile["name"], "Canon EF 16-35mm f/2.8L USM")
        self.assertEqual(profile["camera"], "Canon")
        self.assertAlmostEqual(profile["crop_factor"], 1.0)
        # 默认取畸变最强一档（16mm），不是 35mm
        self.assertAlmostEqual(profile["k1"], EXPECT_16_35_16MM[0], places=4)
        self.assertAlmostEqual(profile["v1"], -0.3176)
        self.assertAlmostEqual(profile["v2"], -0.9708)
        self.assertAlmostEqual(profile["v3"], 0.4369)

        # 指定焦距 35mm 时选 35mm 档，系数明显不同
        profile35 = parse_profile(path, lens_name="Canon EF 16-35mm f/2.8L USM", focal=35)
        self.assertAlmostEqual(profile35["k1"], EXPECT_16_35_35MM[0], places=4)
        self.assertNotAlmostEqual(profile35["k1"], profile["k1"], places=3)

    def test_lensfun_ptlens_fit_matches_model_curve(self):
        path = self._write("slf.xml", LENSFUN_DB_XML)
        p = parse_profile(path, lens_name="Canon EF-S 10-22mm f/3.5-4.5 USM")
        # 10mm ptlens: a=0.01986 b=-0.06874 c=0.05166
        for r in (0.2, 0.4, 0.6, 0.8, 1.0):
            true_scale = 1.0 + r * (0.05166 + r * (-0.06874 + r * 0.01986))
            fitted = 1.0 + p["k1"] * r * r + p["k2"] * r ** 4 + p["k3"] * r ** 6
            self.assertAlmostEqual(fitted, true_scale, delta=0.006)
        # 暗角取最大光圈（f/3.5，暗角最重）且同光圈下取无穷远（distance 最大）
        self.assertAlmostEqual(p["v1"], -2.1271)
        self.assertAlmostEqual(p["v2"], 2.6641)
        self.assertAlmostEqual(p["v3"], -1.2836)
        # 指定焦距时切到对应焦距档：12mm 的畸变与 f/4.5 暗角档，22mm 的暗角档
        p12 = parse_profile(path, lens_name="Canon EF-S 10-22mm f/3.5-4.5 USM", focal=12)
        self.assertNotAlmostEqual(p12["k1"], p["k1"], places=3)
        self.assertAlmostEqual(p12["v1"], -0.7341)
        p22 = parse_profile(path, lens_name="Canon EF-S 10-22mm f/3.5-4.5 USM", focal=22)
        self.assertAlmostEqual(p22["v1"], -0.5)

    def test_lensfun_lens_name_fuzzy_match(self):
        path = self._write("slr-canon.xml", LENSFUN_DB_XML)
        # 不含 "Canon " 前缀、大小写不同也能匹配到唯一镜头
        p = parse_profile(path, lens_name="ef-s 10-22mm F/3.5-4.5 USM")
        self.assertEqual(p["name"], "Canon EF-S 10-22mm f/3.5-4.5 USM")
        # 匹配不到唯一镜头时仍要求选择
        from engine.lens import LensSelectionRequired
        with self.assertRaises(LensSelectionRequired):
            parse_profile(path, lens_name="不存在的镜头")

    def test_parse_lensfun_single_lens_autoselect(self):
        xml = """<?xml version="1.0" encoding="utf-8"?>
<lens>
  <maker>Canon</maker>
  <model>Canon RF 85mm F1.8 MACRO IS STM</model>
  <cropfactor>1</cropfactor>
  <calibration>
    <distortion model="poly5" focal="85" k1="0.02" k2="-0.01"/>
    <vignetting model="pa" focal="85" aperture="1.8" distance="1000" k1="-0.5" k2="0.1" k3="0.02"/>
  </calibration>
</lens>"""
        p = parse_profile(self._write("one.xml", xml))
        self.assertAlmostEqual(p["k1"], 0.02, places=5)
        self.assertAlmostEqual(p["k2"], -0.01, places=5)
        self.assertAlmostEqual(p["v1"], -0.5)

    def test_parse_lensfun_bare_calibration_fragment(self):
        xml = ('<distortion model="poly3" focal="50" k1="0.03"/>'
               '<vignetting model="pa" focal="50" aperture="2" k1="-0.2"/>')
        p = parse_profile(self._write("frag.xml", xml))
        self.assertAlmostEqual(p["k1"], 0.03, places=5)
        self.assertAlmostEqual(p["v1"], -0.2)

    def test_parse_json_profile(self):
        path = self._write(
            "custom.json",
            '{"name": "My Lens", "lens": "50mm", "k1": 0.1, "v1": -0.3, '
            '"focal_length": 50, "crop_factor": 1.0}',
        )
        profile = parse_profile(path)
        self.assertEqual(profile["name"], "My Lens")
        self.assertAlmostEqual(profile["k1"], 0.1)
        self.assertAlmostEqual(profile["v1"], -0.3)

    def test_reject_empty_or_invalid_profile(self):
        path = self._write("empty.lcp", "<x:xmpmeta xmlns:x='adobe:ns:meta/'/>")
        with self.assertRaises(ValueError):
            parse_profile(path)
        missing = os.path.join(self.tmp.name, "missing.lcp")
        with self.assertRaises(ValueError):
            parse_profile(missing)
        bad = self._write("bad.json", "{not json")
        with self.assertRaises(ValueError):
            parse_profile(bad)

    def test_normalize_clamps_and_requires_coefficients(self):
        self.assertIsNone(normalize_lens(None))
        self.assertIsNone(normalize_lens({"name": "all zero"}))
        p = normalize_lens({
            "name": "x" * 300, "k1": 9, "k2": -9, "v1": "bad",
            "distortion_strength": 500, "vignette_strength": -5,
            "crop_factor": 0,
        })
        self.assertEqual(p["k1"], 2.0)
        self.assertEqual(p["k2"], -2.0)
        self.assertEqual(p["v1"], 0.0)
        self.assertEqual(p["distortion_strength"], 100)
        self.assertEqual(p["vignette_strength"], 0)
        self.assertEqual(p["crop_factor"], 1.0)
        self.assertLessEqual(len(p["name"]), 120)

    def test_summary_and_extra_description(self):
        profile = parse_profile(self._write("test.lcp", LCP_XML))
        self.assertIn("k1=-0.1234", lens_summary(profile))
        extra = normalize_extra({"lens": profile})
        self.assertFalse(is_identity_extra(extra))
        self.assertIn("导入镜头校正", describe_extra(None, extra))
        self.assertIn("清除镜头校正", describe_extra(extra, None))
        self.assertIn("镜头校正已调整", describe_extra(extra, normalize_extra({
            "lens": {**profile, "distortion_strength": 50}
        })))


class LensApplyTest(unittest.TestCase):
    def _marker_image(self):
        arr = np.zeros((101, 101, 3), dtype=np.uint8)
        arr[50, 80] = (255, 0, 0)  # 中心 (50,50) 右侧 30px
        return Image.fromarray(arr, "RGB")

    def test_none_or_zero_strength_keeps_image(self):
        img = self._marker_image()
        same = apply_lens_correction(img, None)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(same)))
        lens = {"k1": 0.3, "v1": -0.5, "distortion_strength": 0,
                "vignette_strength": 0}
        out = apply_lens_correction(img, lens)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_distortion_moves_marker_by_polynomial(self):
        img = self._marker_image()
        # 101x101 无焦距信息：按半对角线归一化；自动缩放避免边缘出界。
        # 中心 (50,50)，标记在 dx=30；k1=0.25 时：
        # corner factor=1.25 → zoom=0.8；marker factor=1+0.25*(30/71.418)^2=1.0441
        # 输出位置 dx_out = 30 / (1.0441*0.8) ≈ 35.9 → x ≈ 85.9
        out = apply_lens_correction(img, {"k1": 0.25, "vignette_strength": 0})
        arr = np.asarray(out)
        xs = np.where(arr[:, :, 0].max(axis=0) > 60)[0]
        self.assertGreater(len(xs), 0)
        center_x = float(xs.mean())
        self.assertAlmostEqual(center_x, 85.9, delta=1.2)
        # 强度减半时移动幅度更小（期望 x≈83.0）
        half = np.asarray(apply_lens_correction(
            img, {"k1": 0.25, "distortion_strength": 50, "vignette_strength": 0}
        ))
        half_xs = np.where(half[:, :, 0].max(axis=0) > 60)[0]
        self.assertAlmostEqual(float(half_xs.mean()), 83.0, delta=1.2)
        self.assertLess(float(half_xs.mean()), center_x)

    def test_vignette_correction_brightens_corners(self):
        img = Image.new("RGB", (101, 101), (128, 128, 128))
        out = apply_lens_correction(
            img, {"v1": -0.5, "distortion_strength": 0}
        )
        arr = np.asarray(out).astype(int)
        center = arr[50, 50, 0]
        corner = arr[0, 0, 0]
        self.assertGreater(corner, center)
        self.assertEqual(center, 128)

    def test_pipeline_applies_lens_first_and_preserves_extra(self):
        img = self._marker_image()
        base_params = {
            "adjust": [0] * 5, "tones": [0] * 5, "local": [0] * 5,
            "filter": None, "hsl": [0] * 24, "wb_gains": None,
            "effects": [0] * 6, "extra": None,
        }
        plain = apply_pipeline(img, base_params)
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(plain)))
        lens_params = dict(base_params, extra={"lens": {
            "name": "Test", "k1": 0.25, "vignette_strength": 0,
        }})
        corrected = apply_pipeline(img, lens_params)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(corrected)))


class LensUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        self.img_path = os.path.join(self.tmp.name, "photo.png")
        img = Image.new("RGB", (120, 90), (120, 130, 140))
        arr = np.asarray(img).copy()
        arr[10:20, 10:20] = (240, 240, 240)
        Image.fromarray(arr, "RGB").save(self.img_path)
        self.lcp_path = os.path.join(self.tmp.name, "test.lcp")
        with open(self.lcp_path, "w", encoding="utf-8") as fh:
            fh.write(LCP_XML)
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

    def test_import_profile_updates_controls_history_and_render(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.img_path))
        before = w._current.copy()
        self.assertFalse(w._lens_sliders["distortion"].isEnabled())
        self.assertFalse(w._clear_lens_button.isEnabled())
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(self.lcp_path, ""),
        ):
            w._on_import_lens()
        QApplication.processEvents()
        self.assertIsNotNone(w._lens_profile)
        self.assertIn("EF-S18-55mm", w._lens_name_label.text())
        self.assertTrue(w._lens_sliders["distortion"].isEnabled())
        self.assertTrue(w._clear_lens_button.isEnabled())
        self.assertEqual(w._lens_sliders["distortion"].value(), 100)
        lens = w._current_extra()["lens"]
        self.assertAlmostEqual(lens["k1"], -0.1234)
        self.assertIn("镜头校正", w._history[w._history_index].label)
        self.assertFalse(np.array_equal(np.asarray(before), np.asarray(w._current)))

        # 调低强度进入当前参数，清零即不校正
        w._lens_sliders["distortion"].setValue(50)
        QApplication.processEvents()
        self.assertEqual(w._current_extra()["lens"]["distortion_strength"], 50)
        w._lens_sliders["distortion"].setValue(0)
        w._lens_sliders["vignette"].setValue(0)
        QApplication.processEvents()
        self.assertTrue(np.array_equal(np.asarray(before), np.asarray(w._current)))

        # 清除配置后回到未导入状态
        w._on_clear_lens()
        QApplication.processEvents()
        self.assertIsNone(w._lens_profile)
        self.assertIsNone(w._current_extra()["lens"])
        self.assertFalse(w._lens_sliders["distortion"].isEnabled())
        self.assertIn("清除镜头校正", w._history[w._history_index].label)

    def test_undo_restores_lens_profile(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.img_path))
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(self.lcp_path, ""),
        ):
            w._on_import_lens()
        self.assertIsNotNone(w._lens_profile)
        w._undo()
        QApplication.processEvents()
        self.assertIsNone(w._lens_profile)
        self.assertIsNone(w._current_extra()["lens"])
        self.assertFalse(w._lens_sliders["distortion"].isEnabled())

    def test_invalid_profile_shows_warning(self):
        w = self._new_window()
        bad = os.path.join(self.tmp.name, "bad.lcp")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write("<x:xmpmeta xmlns:x='adobe:ns:meta/'/>")
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(bad, ""),
        ), patch("app.main_window.QMessageBox.warning") as warn:
            w._on_import_lens()
        self.assertTrue(warn.called)
        self.assertIsNone(w._lens_profile)

    def test_import_lensfun_database_prompts_for_lens(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.img_path))
        db_path = os.path.join(self.tmp.name, "slr-canon.xml")
        with open(db_path, "w", encoding="utf-8") as fh:
            fh.write(LENSFUN_DB_XML)
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(db_path, ""),
        ), patch(
            "app.main_window.QInputDialog.getItem",
            return_value=("Canon EF 16-35mm f/2.8L USM", True),
        ) as ask:
            w._on_import_lens()
        QApplication.processEvents()
        self.assertTrue(ask.called)
        self.assertIsNotNone(w._lens_profile)
        self.assertEqual(w._lens_profile["name"], "Canon EF 16-35mm f/2.8L USM")
        self.assertAlmostEqual(w._lens_profile["k1"], EXPECT_16_35_16MM[0], places=4)
        self.assertIn("Canon EF 16-35mm", w._lens_name_label.text())

    def test_import_lensfun_cancel_prompt_keeps_state(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.img_path))
        db_path = os.path.join(self.tmp.name, "slr-canon.xml")
        with open(db_path, "w", encoding="utf-8") as fh:
            fh.write(LENSFUN_DB_XML)
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(db_path, ""),
        ), patch(
            "app.main_window.QInputDialog.getItem",
            return_value=("", False),
        ):
            w._on_import_lens()
        QApplication.processEvents()
        self.assertIsNone(w._lens_profile)

    def test_exif_lens_hint_reads_lens_and_focal(self):
        from engine.lens import exif_lens_hint
        jpg = os.path.join(self.tmp.name, "exif.jpg")
        img = Image.new("RGB", (64, 64), (100, 100, 100))
        exif = img.getexif()
        exif[0xA434] = "EF-S18-55mm f/3.5-5.6 IS II"
        exif[0x8769] = {0x920A: 18.0}
        try:
            img.save(jpg, exif=exif)
        except Exception:
            self.skipTest("当前 Pillow 版本不支持写入该 EXIF 标签")
        lens_model, focal = exif_lens_hint(jpg)
        if not lens_model:
            self.skipTest("Pillow 未把 LensModel 写入/读回 EXIF")
        self.assertIn("18-55", lens_model)
        self.assertAlmostEqual(focal, 18.0, delta=0.5)
        self.assertEqual(exif_lens_hint(""), (None, 0.0))
        self.assertEqual(exif_lens_hint(os.path.join(self.tmp.name, "missing.jpg")), (None, 0.0))

    def test_lens_profile_survives_preset_roundtrip(self):
        from engine.presets import make_preset, normalize_payload
        profile = parse_profile(self.lcp_path)
        extra = normalize_extra({"lens": profile})
        preset = make_preset(
            "镜头配方", [0] * 5, [0, 0, 0, 0, 0], [0] * 5, extra=extra
        )
        loaded = normalize_payload(preset)
        self.assertEqual(loaded["extra"]["lens"]["name"], profile["name"])
        self.assertAlmostEqual(loaded["extra"]["lens"]["k1"], -0.1234)


if __name__ == "__main__":
    unittest.main(verbosity=2)
