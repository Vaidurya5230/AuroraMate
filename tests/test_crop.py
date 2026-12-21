"""裁剪模块回归测试（标准库 unittest，零依赖）。

覆盖比例框计算、越界钳制、蒙版同步裁剪。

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

from engine.crop import PRESETS, apply_crop, crop_mask, fit_ratio_box


class FitRatioBoxTest(unittest.TestCase):

    def test_square_from_landscape(self):
        """400x200 图放 1:1 → 200x200 居中。"""
        box = fit_ratio_box((400, 200), 1, 1)
        self.assertEqual(box, (100, 0, 200, 200))

    def test_square_from_portrait(self):
        box = fit_ratio_box((200, 400), 1, 1)
        self.assertEqual(box, (0, 100, 200, 200))

    def test_wide_ratio(self):
        """16:9 在 400x200 图上 → 400x225 超高，应改为 355x200 左右。"""
        x, y, w, h = fit_ratio_box((400, 200), 16, 9)
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.05)
        self.assertLessEqual(w, 400)
        self.assertLessEqual(h, 200)
        self.assertEqual(x, (400 - w) // 2)
        self.assertEqual(y, (200 - h) // 2)

    def test_invalid_ratio_returns_full(self):
        self.assertEqual(fit_ratio_box((400, 200), 0, 0), (0, 0, 400, 200))
        self.assertEqual(fit_ratio_box((400, 200), -1, 1), (0, 0, 400, 200))

    def test_all_presets_fit_inside_image(self):
        for name, (rw, rh) in PRESETS.items():
            if rw == 0:
                continue
            with self.subTest(预设=name):
                x, y, w, h = fit_ratio_box((600, 400), rw, rh)
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + w, 600)
                self.assertLessEqual(y + h, 400)


class ApplyCropTest(unittest.TestCase):

    def setUp(self):
        self.img = Image.new("RGB", (100, 80), (128, 128, 128))

    def test_basic_crop(self):
        out = apply_crop(self.img, (10, 20, 30, 40))
        self.assertEqual(out.size, (30, 40))

    def test_out_of_bounds_is_clamped(self):
        """裁剪框超出图像时钳到合法范围，不抛异常、尺寸合法。"""
        out = apply_crop(self.img, (90, 70, 1000, 1000))
        self.assertEqual(out.size, (10, 10))
        out2 = apply_crop(self.img, (-50, -50, 30, 30))
        self.assertEqual(out2.size, (30, 30))

    def test_crop_mask_matches_image(self):
        mask = np.linspace(0, 1, 100 * 80, dtype=np.float32).reshape(80, 100)
        cropped = crop_mask(mask, (10, 20, 30, 40))
        self.assertEqual(cropped.shape, (40, 30))
        np.testing.assert_allclose(cropped, mask[20:60, 10:40])

    def test_crop_mask_none(self):
        self.assertIsNone(crop_mask(None, (10, 20, 30, 40)))

    def test_original_intact(self):
        before = self.img.tobytes()
        apply_crop(self.img, (10, 20, 30, 40))
        self.assertEqual(self.img.tobytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
