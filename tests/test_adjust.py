"""调整引擎回归测试（标准库 unittest，零依赖）。

关键性质：所有调整在参数 0 时必须是恒等的（不改变像素），
且绝不修改传入的原图（非破坏性编辑的地基）。

运行：
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.adjust import (
    adjust_brightness,
    adjust_contrast,
    adjust_sharpness,
    adjust_saturation,
    adjust_temperature,
    adjust_tones,
    temperature_kelvin_delta,
    temperature_to_kelvin,
)
from engine.image_io import to_bytes


def sample_image():
    """一张有代表性的小图：暗/中/亮 + 彩色 + 灰阶。"""
    arr = np.array([
        [[0, 0, 0], [64, 64, 64], [255, 255, 255]],
        [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        [[128, 128, 128], [200, 100, 50], [30, 60, 90]],
    ], dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


class AdjustTest(unittest.TestCase):

    def setUp(self):
        self.img = sample_image()
        self.before = to_bytes(self.img)

    def assert_unchanged(self, out):
        self.assertEqual(to_bytes(out), self.before)

    def assert_original_intact(self):
        self.assertEqual(to_bytes(self.img), self.before, "原图被修改了")

    def test_zero_is_identity(self):
        """所有参数 0 必须原样返回。"""
        cases = {
            "亮度": adjust_brightness(self.img, 0),
            "对比度": adjust_contrast(self.img, 0),
            "饱和度": adjust_saturation(self.img, 0),
            "色温": adjust_temperature(self.img, 0),
            "锐化": adjust_sharpness(self.img, 0),
            "色调": adjust_tones(self.img, 0, 0, 0, 0, 0),
        }
        for label, out in cases.items():
            with self.subTest(调整=label):
                self.assertEqual(to_bytes(out), self.before, f"{label} 0 值改变了图像")

    def test_non_destructive(self):
        """调用调整后传入的原图不能变。"""
        adjust_brightness(self.img, 50)
        adjust_contrast(self.img, 30)
        adjust_saturation(self.img, -40)
        adjust_temperature(self.img, 20)
        self.assert_original_intact()

    def test_brightness_direction_and_clip(self):
        out = adjust_brightness(self.img, 50)
        self.assertEqual(out.size, self.img.size)
        self.assertEqual(out.getpixel((0, 0)), (50, 50, 50), "亮度应整体抬升")
        self.assertEqual(out.getpixel((2, 0)), (255, 255, 255), "超出 255 应截断")
        out_neg = adjust_brightness(self.img, -50)
        self.assertEqual(out_neg.getpixel((2, 0)), (205, 205, 205))

    def test_contrast_expands_around_midgray(self):
        out = adjust_contrast(self.img, 100)
        # 灰 64 比中灰 128 低 64 → 加倍后低 128 → 0
        self.assertEqual(out.getpixel((1, 0))[0], 0)
        # 灰 128 本身保持不变
        self.assertAlmostEqual(out.getpixel((0, 2))[0], 128, delta=1)
        # 灰 200 比 128 高 72 → 加倍后高 144 → 272 → 截断 255
        self.assertEqual(out.getpixel((1, 2))[0], 255)

    def test_saturation_minus_100_is_gray(self):
        out = adjust_saturation(self.img, -100)
        for y in range(out.height):
            for x in range(out.width):
                r, g, b = out.getpixel((x, y))
                self.assertLessEqual(max(r, g, b) - min(r, g, b), 1,
                                     f"({x},{y}) 未变灰: {r,g,b}")

    def test_temperature_red_blue_opposite(self):
        warm = adjust_temperature(self.img, 50)
        cool = adjust_temperature(self.img, -50)
        gray_px = (0, 2)  # (128,128,128)
        wr, _, wb = warm.getpixel(gray_px)
        cr, _, cb = cool.getpixel(gray_px)
        self.assertGreater(wr, wb, "暖色应红>蓝")
        self.assertGreater(cb, cr, "冷色应蓝>红")
        # 中灰未触顶，暖化的红应等于冷化的蓝（对称）
        self.assertAlmostEqual(wr, cb, delta=1)
        self.assertAlmostEqual(wb, cr, delta=1)

    def test_tones_keep_black_white(self):
        out = adjust_tones(self.img, 30, -20, 10, 15, -25)
        self.assertEqual(out.getpixel((0, 0)), (0, 0, 0), "纯黑应保留")
        self.assertEqual(out.getpixel((2, 0)), (255, 255, 255), "纯白应保留")

    def test_temperature_extremes_keep_channels_visible(self):
        gray = Image.new("RGB", (4, 4), (128, 128, 128))
        warm = adjust_temperature(gray, 100).getpixel((0, 0))
        cool = adjust_temperature(gray, -100).getpixel((0, 0))
        self.assertGreater(warm[2], 0, "暖化拉满也不应把蓝通道清零")
        self.assertGreater(cool[0], 0, "冷化拉满也不应把红通道清零")
        self.assertGreater(warm[0], 128)
        self.assertLess(warm[2], 128)
        self.assertGreater(cool[2], 128)
        self.assertLess(cool[0], 128)
        self.assertAlmostEqual(warm[0], cool[2], delta=1)
        self.assertAlmostEqual(warm[2], cool[0], delta=1)
        # 中间值单调增强
        mid = adjust_temperature(gray, 50).getpixel((0, 0))
        self.assertLess(warm[0], 255)
        self.assertLess(mid[0], warm[0])
        self.assertGreater(mid[0], 128)

    def test_five_tone_zones_shift_their_range(self):
        """五段影调：黑色/白色分别影响暗部与亮部，中间三项影响对应中间范围。"""
        # 纯灰度图，便于观察每个亮度点被抬升还是压低
        values = [16, 52, 102, 128, 154, 204, 240]
        arr = np.array([[[v, v, v] for v in values]], dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        up = adjust_tones(img, 60, 0, 0, 0, 0)       # 只抬黑色
        self.assertGreater(up.getpixel((1, 0))[0], 52)
        self.assertEqual(up.getpixel((5, 0))[0], 204, "远处高光不受黑色影响")
        down = adjust_tones(img, 0, 0, 0, 0, -50)    # 只压白色
        self.assertLess(down.getpixel((6, 0))[0], 240)
        self.assertEqual(down.getpixel((1, 0))[0], 52, "远处暗部不受白色影响")
        mid = adjust_tones(img, 0, 0, 50, 0, 0)      # 只抬中间调
        self.assertGreater(mid.getpixel((3, 0))[0], 128)

    def test_sharpness_zero_copy_is_independent(self):
        out = adjust_sharpness(self.img, 0)
        self.assertIsNot(out, self.img, "0 值应返回副本而非原对象")
        self.assert_original_intact()


class TemperatureKelvinTest(unittest.TestCase):
    def test_slider_maps_to_kelvin(self):
        self.assertEqual(temperature_to_kelvin(0), 5500)
        self.assertEqual(temperature_to_kelvin(-100), 2500)
        self.assertEqual(temperature_to_kelvin(100), 12000)

    def test_out_of_range_is_clamped(self):
        self.assertEqual(temperature_to_kelvin(-999), 2500)
        self.assertEqual(temperature_to_kelvin(999), 12000)

    def test_delta_uses_kelvin_not_slider_units(self):
        self.assertEqual(temperature_kelvin_delta(0, 10), 650)
        self.assertEqual(temperature_kelvin_delta(0, -10), -300)
        self.assertEqual(temperature_kelvin_delta(20, 30), 650)


if __name__ == "__main__":
    unittest.main(verbosity=2)
