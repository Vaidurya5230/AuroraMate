"""胶片颗粒引擎回归测试。"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.grain import apply_grain, apply_grain_to_image, grain_cell
from PIL import Image


class GrainTest(unittest.TestCase):
    def setUp(self):
        self.img = np.ones((80, 90, 3), dtype=np.float32) * 0.5

    def test_zero_is_identity_and_independent(self):
        out = apply_grain(self.img, 0)
        self.assertTrue(np.array_equal(out, self.img))
        self.assertIsNot(out, self.img)

    def test_nonzero_changes_pixels(self):
        out = apply_grain(self.img, 60)
        self.assertFalse(np.array_equal(out, self.img))
        self.assertTrue(np.all(out >= 0.0) and np.all(out <= 1.0))

    def test_does_not_modify_input(self):
        before = self.img.copy()
        apply_grain(self.img, 100)
        self.assertTrue(np.array_equal(self.img, before))

    def test_fixed_seed_is_reproducible(self):
        a = apply_grain(self.img, 70, size=3, colorize=20, seed=42)
        b = apply_grain(self.img, 70, size=3, colorize=20, seed=42)
        self.assertTrue(np.array_equal(a, b))
        c = apply_grain(self.img, 70, size=3, colorize=20, seed=43)
        self.assertFalse(np.array_equal(a, c))

    def test_dark_areas_get_more_grain(self):
        img = np.zeros((80, 90, 3), dtype=np.float32)
        img[:40] = 0.02
        img[40:] = 0.95
        out = apply_grain(img, 100, size=2)
        dark_std = float(np.std(out[:40, :, 0] - img[:40, :, 0]))
        bright_std = float(np.std(out[40:, :, 0] - img[40:, :, 0]))
        self.assertGreater(dark_std, bright_std)

    def test_neutral_grain_keeps_channels_together(self):
        out = apply_grain(self.img, 80, colorize=0)
        dr = out[..., 0] - self.img[..., 0]
        dg = out[..., 1] - self.img[..., 1]
        db = out[..., 2] - self.img[..., 2]
        self.assertTrue(np.array_equal(dr, dg))
        self.assertTrue(np.array_equal(dr, db))

    def test_colorize_adds_channel_difference(self):
        out = apply_grain(self.img, 80, colorize=100)
        dr = out[..., 0] - self.img[..., 0]
        dg = out[..., 1] - self.img[..., 1]
        self.assertFalse(np.array_equal(dr, dg))

    def test_size_increases_coarseness_and_tile_period(self):
        self.assertLess(grain_cell(1), grain_cell(4))
        self.assertGreaterEqual(grain_cell(4), 1000, "大颗粒平铺周期应足够大")
        self.assertGreaterEqual(grain_cell(1), 512, "最小颗粒的平铺周期也应足够大")
        fine = apply_grain(self.img, 90, size=1)[..., 0]
        coarse = apply_grain(self.img, 90, size=4)[..., 0]
        fine_jump = float(np.abs(np.diff(fine, axis=1)).mean())
        coarse_jump = float(np.abs(np.diff(coarse, axis=1)).mean())
        self.assertLess(coarse_jump, fine_jump, "size 越大颗粒应越粗（相邻变化更小）")

    def test_pil_version_returns_new_image(self):
        image = Image.new("RGB", (30, 40), (128, 128, 128))
        out = apply_grain_to_image(image, 50)
        self.assertIsNot(out, image)
        self.assertEqual(out.size, image.size)
        self.assertEqual(image.getpixel((5, 5)), (128, 128, 128))


if __name__ == "__main__":
    unittest.main()
