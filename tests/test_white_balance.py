"""一键白平衡回归测试（标准库 unittest）。"""

import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.image_io import to_bytes
from engine.white_balance import (
    apply_white_balance, describe_gains, estimate_white_balance, normalize_gains,
)


def cast_image():
    """偏暖的灰底 + 一小块纯红，模拟一张有中性参考物的偏色照片。"""
    arr = np.zeros((30, 30, 3), dtype=np.uint8)
    arr[:] = (154, 128, 115)
    arr[:6, :6] = (255, 0, 0)
    return Image.fromarray(arr, "RGB")


class WhiteBalanceTest(unittest.TestCase):
    def test_none_and_identity_are_copies(self):
        img = cast_image()
        before = to_bytes(img)
        for gains in (None, (1, 1, 1)):
            with self.subTest(gains=gains):
                out = apply_white_balance(img, gains)
                self.assertEqual(to_bytes(out), before)
                self.assertIsNot(out, img)
        self.assertEqual(to_bytes(img), before, "原图被修改了")

    def test_gain_direction(self):
        img = Image.new("RGB", (2, 2), (100, 100, 100))
        out = apply_white_balance(img, (0.8, 1.0, 1.2))
        self.assertEqual(out.getpixel((0, 0)), (80, 100, 120))

    def test_estimate_corrects_color_cast(self):
        img = cast_image()
        gains = estimate_white_balance(img)
        self.assertLess(gains[0], 1.0, "偏暖图应压低红通道")
        self.assertGreater(gains[2], 1.0, "偏暖图应抬高蓝通道")
        self.assertEqual(gains[1], 1.0)
        after = apply_white_balance(img, gains).getpixel((20, 20))
        self.assertLessEqual(max(after) - min(after), 3, "校正后灰底应接近中性")

    def test_normalize_gains_clamps_and_normalizes(self):
        self.assertEqual(normalize_gains((0.1, 0.5, 9)), (0.5, 1.0, 2.0))
        with self.assertRaises(ValueError):
            normalize_gains((1, 1))
        self.assertIn("R×1.00", describe_gains(None))

    def test_non_destructive_after_correction(self):
        img = cast_image()
        before = to_bytes(img)
        apply_white_balance(img, (0.8, 1.0, 1.2))
        self.assertEqual(to_bytes(img), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
