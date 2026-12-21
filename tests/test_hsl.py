"""HSL 分区调色回归测试（标准库 unittest）。"""

import os
import sys
import unittest

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.hsl import HSL_CHANNELS, adjust_hsl, normalize_hsl_values
from engine.image_io import to_bytes


def sample_image():
    """红、蓝、灰三个代表像素。"""
    import numpy as np

    arr = np.array([
        [[200, 40, 40], [40, 40, 200]],
        [[128, 128, 128], [120, 130, 140]],
    ], dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


class HslEngineTest(unittest.TestCase):
    def setUp(self):
        self.img = sample_image()
        self.before = to_bytes(self.img)

    def test_zero_is_identity_and_original_intact(self):
        out = adjust_hsl(self.img, None)
        self.assertEqual(to_bytes(out), self.before)
        self.assertEqual(to_bytes(self.img), self.before)

    def test_red_saturation_only_affects_reds(self):
        out = adjust_hsl(self.img, {"red": (0, 50, 0)})
        red = out.getpixel((0, 0))
        blue = out.getpixel((1, 0))
        gray = out.getpixel((0, 1))
        self.assertLess(red[1], 40, "红的饱和度提高后，绿通道应被压低")
        self.assertEqual(red[0], 200, "饱和度高时红通道不该被压低")
        self.assertEqual(blue, (40, 40, 200), "调红不应该影响纯蓝")
        self.assertEqual(gray, (128, 128, 128), "灰度不应被 HSL 改动")

    def test_hue_shift_moves_red_toward_orange(self):
        out = adjust_hsl(self.img, {"red": (50, 0, 0)})
        r, g, b = out.getpixel((0, 0))
        self.assertGreater(g, 40, "色相正移应让红往橙方向偏（绿通道上升）")
        self.assertLessEqual(b, 40 + 1)

    def test_lightness_raises_value(self):
        out = adjust_hsl(self.img, {"red": (0, 0, 50)})
        r, g, b = out.getpixel((0, 0))
        self.assertGreater(r, 200, "明亮度正值应抬高红通道")
        self.assertGreater(g, 40)

    def test_other_channels_untouched_for_pure_red(self):
        out = adjust_hsl(self.img, {"blue": (30, 30, 30)})
        self.assertEqual(out.getpixel((0, 0)), (200, 40, 40))

    def test_parameter_forms_and_clamping(self):
        values = normalize_hsl_values({"red": (999, -999, 10)})
        self.assertEqual(tuple(values[0]), (100, -100, 10))
        flat = normalize_hsl_values([1] * 24)
        self.assertEqual(flat.shape, (8, 3))
        self.assertEqual(tuple(flat[-1]), (1, 1, 1))
        self.assertEqual(len(HSL_CHANNELS), 8)

    def test_bad_shape_raises(self):
        with self.assertRaises(ValueError):
            normalize_hsl_values([1, 2, 3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
