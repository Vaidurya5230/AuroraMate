"""曲线/色阶/清晰度/去雾/自动色调/旋转翻转与参数归一化测试。"""

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.auto_tone import apply_auto_tone, estimate_auto_tone  # noqa: E402
from engine.clarity import apply_clarity  # noqa: E402
from engine.curves import apply_curves, curve_lut  # noqa: E402
from engine.dehaze import apply_dehaze  # noqa: E402
from engine.extra import (  # noqa: E402
    DEFAULT_EXTRA,
    describe_extra,
    is_identity_extra,
    normalize_curves,
    normalize_extra,
    normalize_levels,
)
from engine.levels import apply_levels  # noqa: E402
from engine.transform import (  # noqa: E402
    apply_transform,
    flip_horizontal,
    flip_mask,
    normalize_rotation,
    rotate_image,
    rotate_mask,
)


def make_pattern(w=80, h=60):
    img = Image.new("RGB", (w, h), (100, 120, 140))
    d = ImageDraw.Draw(img)
    for i in range(0, w, 10):
        d.rectangle((i, 0, i + 4, h), fill=(230, 200, 70))
    for j in range(0, h, 12):
        d.line((0, j, w, j), fill=(30, 40, 50), width=2)
    return img


class ExtraToolsTests(unittest.TestCase):
    def setUp(self):
        self.img = make_pattern()

    # ---- 曲线 ----
    def test_curves_identity(self):
        out = apply_curves(self.img, {"master": [[0, 0], [1, 1]]})
        self.assertEqual(out.size, self.img.size)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.img)))

    def test_curves_master_brighten(self):
        out = apply_curves(self.img, {"master": [[0, 0], [0.5, 0.8], [1, 1]]})
        self.assertGreater(float(np.asarray(out).mean()), float(np.asarray(self.img).mean()))

    def test_curves_single_channel_only_affects_that_channel(self):
        out = apply_curves(self.img, {"red": [[0, 0], [0.5, 0.9], [1, 1]]})
        a, b = np.asarray(self.img), np.asarray(out)
        self.assertGreater(int(b[:, :, 0].mean()), int(a[:, :, 0].mean()))
        self.assertTrue(np.array_equal(a[:, :, 1], b[:, :, 1]))
        self.assertTrue(np.array_equal(a[:, :, 2], b[:, :, 2]))

    def test_curve_lut_endpoints(self):
        lut = curve_lut([[0, 0], [0.5, 0.25], [1, 1]])
        self.assertEqual(int(lut[0]), 0)
        self.assertEqual(int(lut[255]), 255)

    def test_curve_lut_is_smooth_monotonic_pchip(self):
        pts = [[0, 0], [0.25, 0.1], [0.5, 0.6], [0.75, 0.85], [1, 1]]
        lut = curve_lut(pts)
        self.assertIsNotNone(lut)
        # 单调控制点下，单调三次样条不应出现反向震荡
        self.assertTrue(np.all(np.diff(lut) >= -1e-3))
        self.assertGreaterEqual(float(lut.min()), 0.0)
        self.assertLessEqual(float(lut.max()), 255.0)
        # 与旧的分段线性插值有明显区别（过渡更平滑）
        linear = np.interp(
            np.arange(256),
            [p[0] * 255.0 for p in pts],
            [p[1] * 255.0 for p in pts],
        )
        self.assertGreater(float(np.max(np.abs(lut - linear))), 1.0)
        # 平段不产生过冲（普通三次样条容易出现鼓包）
        flat = curve_lut([[0, 0], [0.3, 0.8], [0.6, 0.8], [1, 1]])
        self.assertLessEqual(float(flat[77:153].max()), 0.8 * 255 + 1.0)
        self.assertGreaterEqual(float(flat[77:153].min()), 0.8 * 255 - 1.0)

    # ---- 色阶 ----
    def test_levels_identity(self):
        out = apply_levels(self.img, [0, 255, 100, 0, 255])
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.img)))

    def test_levels_input_stretch_increases_contrast(self):
        out = apply_levels(self.img, [40, 210, 100, 0, 255])
        self.assertGreater(float(np.asarray(out).std()), float(np.asarray(self.img).std()))

    def test_levels_gamma_brightens(self):
        out = apply_levels(self.img, [0, 255, 160, 0, 255])
        self.assertGreater(float(np.asarray(out).mean()), float(np.asarray(self.img).mean()))

    def test_levels_output_range(self):
        out = apply_levels(self.img, [0, 255, 100, 20, 200])
        a = np.asarray(out)
        self.assertGreaterEqual(int(a.min()), 20)
        self.assertLessEqual(int(a.max()), 200)

    # ---- 清晰度 ----
    def test_clarity_identity(self):
        out = apply_clarity(self.img, 0)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.img)))

    def test_clarity_increases_local_contrast(self):
        out = apply_clarity(self.img, 80)
        a = np.asarray(self.img).astype(np.float32)
        b = np.asarray(out).astype(np.float32)
        lap_a = np.abs(a[:, 1:-1] - 0.5 * (a[:, :-2] + a[:, 2:])).mean()
        lap_b = np.abs(b[:, 1:-1] - 0.5 * (b[:, :-2] + b[:, 2:])).mean()
        self.assertGreater(float(lap_b), float(lap_a))

    def test_clarity_uniform_color_unchanged(self):
        flat = Image.new("RGB", (40, 40), (120, 90, 60))
        out = apply_clarity(flat, 100)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(flat)))

    # ---- 去雾 ----
    def test_dehaze_identity(self):
        out = apply_dehaze(self.img, 0)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(self.img)))

    def test_dehaze_boosts_contrast_on_hazy_image(self):
        # 模拟雾：原图向浅灰大气光混合
        a = np.asarray(self.img).astype(np.float32)
        hazy = Image.fromarray(np.clip(a * 0.55 + 200 * 0.45, 0, 255).astype(np.uint8), "RGB")
        out = apply_dehaze(hazy, 80)
        self.assertEqual(out.size, hazy.size)
        self.assertGreater(float(np.asarray(out).std()), float(np.asarray(hazy).std()))

    # ---- 自动色调 ----
    def test_auto_tone_estimate_and_apply(self):
        # 低对比 + 偏红
        a = np.asarray(self.img).astype(np.float32)
        cast = np.clip(a * 0.4 + np.array([165, 120, 105]) * 0.6, 0, 255).astype(np.uint8)
        img = Image.fromarray(cast, "RGB")
        params = estimate_auto_tone(img)
        self.assertEqual(len(params), 6)
        self.assertAlmostEqual(params[4], 1.0, places=3)
        # 偏红图应压低红通道、抬高偏弱的蓝通道（增益方向不能反）
        self.assertLess(params[3], 1.0, "偏红图应降低红通道增益")
        self.assertGreater(params[5], 1.0, "偏弱的蓝通道应被抬高")
        out = apply_auto_tone(img, params)
        self.assertEqual(out.size, img.size)
        self.assertGreater(float(np.asarray(out).std()), float(np.asarray(img).std()))
        before_cast = float(cast[..., 0].mean()) - float(cast[..., 1].mean())
        out_arr = np.asarray(out, dtype=np.float32)
        after_cast = float(out_arr[..., 0].mean()) - float(out_arr[..., 1].mean())
        self.assertLess(after_cast, before_cast, "自动色调应减轻偏红，而不是加重")

    def test_auto_tone_strength_zero_identity(self):
        params = estimate_auto_tone(self.img)
        self.assertTrue(np.array_equal(
            np.asarray(apply_auto_tone(self.img, params, 0)), np.asarray(self.img)
        ))

    # ---- 旋转与翻转 ----
    def test_rotate_clockwise_90(self):
        img = Image.new("RGB", (4, 2))
        px = img.load()
        for y in range(2):
            for x in range(4):
                px[x, y] = (x * 10 + y, 0, 0)
        out = rotate_image(img, 90)
        self.assertEqual(out.size, (2, 4))
        # 顺时针 90°：(x,y)->(H-1-y, x)，H=2
        self.assertEqual(out.getpixel((1, 0))[0], 0)   # 原 (0,0)=0
        self.assertEqual(out.getpixel((0, 0))[0], 1)   # 原 (0,1)=1
        self.assertEqual(out.getpixel((1, 3))[0], 30)  # 原 (3,0)=30
        self.assertEqual(out.getpixel((0, 3))[0], 31)  # 原 (3,1)=31

    def test_rotate_180_and_flip(self):
        out180 = rotate_image(self.img, 180)
        expected = flip_horizontal(self.img.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        self.assertTrue(np.array_equal(np.asarray(out180), np.asarray(expected)))

    def test_normalize_rotation(self):
        self.assertEqual(normalize_rotation(-90), 270)
        self.assertEqual(normalize_rotation(450), 90)
        self.assertEqual(normalize_rotation("bad"), 0)

    def test_transform_syncs_mask(self):
        mask = np.zeros((2, 4), dtype=np.float32)
        mask[0, 0] = 1.0
        img = Image.new("RGB", (4, 2), (10, 20, 30))
        out_img, out_mask = apply_transform(img, 90, False, mask)
        self.assertEqual(out_img.size, (2, 4))
        self.assertEqual(out_mask.shape, (4, 2))
        # 顺时针 90° 后，原 (0,0) 到新 (1,0)，即数组 [0, 1]
        self.assertEqual(float(out_mask[0, 1]), 1.0)
        flipped = flip_mask(out_mask)
        self.assertEqual(float(flipped[0, 0]), 1.0)
        self.assertTrue(np.array_equal(rotate_mask(mask, 0), mask))

    # ---- 参数归一化 ----
    def test_normalize_extra_defaults_and_clamping(self):
        self.assertTrue(is_identity_extra(DEFAULT_EXTRA))
        e = normalize_extra({"clarity": 500, "dehaze": -10, "levels": [0, 255, 100, 0, 255],
                             "curves": {"red": [[0, 0], [0.5, 2], [1, 1]]}})
        self.assertEqual(e["clarity"], 100)
        self.assertEqual(e["dehaze"], 0)
        self.assertIsNone(e["levels"])
        self.assertIn("red", e["curves"])
        self.assertLessEqual(e["curves"]["red"][1][1], 1.0)
        self.assertFalse(is_identity_extra(e))

    def test_normalize_levels_and_curves_edge(self):
        self.assertIsNone(normalize_curves({"master": [[0, 0], [1, 1]]}))
        self.assertIsNone(normalize_levels("bad"))
        self.assertTrue(describe_extra(DEFAULT_EXTRA, {"clarity": 30, "dehaze": 20}))


if __name__ == "__main__":
    unittest.main()
