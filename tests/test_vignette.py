"""暗角引擎回归测试。"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.vignette import apply_vignette, apply_vignette_to_image, vignette_weight
from PIL import Image


class VignetteTest(unittest.TestCase):
    def setUp(self):
        self.img = np.ones((40, 60, 3), dtype=np.float32) * 0.8

    def test_zero_is_identity_and_independent(self):
        out = apply_vignette(self.img, 0)
        self.assertTrue(np.array_equal(out, self.img))
        self.assertIsNot(out, self.img)

    def test_center_brighter_than_corner(self):
        out = apply_vignette(self.img, 80)
        center = out[20, 30, 0]
        corner = out[0, 0, 0]
        self.assertGreater(center, corner)
        self.assertAlmostEqual(center, 0.8, places=5)

    def test_stronger_strength_darker_corner(self):
        weak = apply_vignette(self.img, 30)[0, 0, 0]
        strong = apply_vignette(self.img, 90)[0, 0, 0]
        self.assertLess(strong, weak)
        self.assertGreaterEqual(strong, 0.0)

    def test_does_not_modify_input(self):
        before = self.img.copy()
        apply_vignette(self.img, 100)
        self.assertTrue(np.array_equal(self.img, before))

    def test_larger_radius_covers_more_area(self):
        mid = (20, 15)
        small = vignette_weight(40, 60, radius=10, softness=20)[mid]
        large = vignette_weight(40, 60, radius=90, softness=20)[mid]
        self.assertGreater(large, small)

    def test_wide_and_tall_images_keep_dark_corners(self):
        for shape in ((30, 600), (600, 30), (40, 60)):
            weight = vignette_weight(*shape)
            self.assertAlmostEqual(weight[0, 0], 1.0, places=2)
            self.assertLess(weight[shape[0] // 2, shape[1] // 2], 0.05)

    def test_pil_version_returns_new_image(self):
        image = Image.new("RGB", (20, 20), (200, 200, 200))
        out = apply_vignette_to_image(image, 60)
        self.assertIsNot(out, image)
        self.assertEqual(out.size, image.size)
        self.assertLess(out.getpixel((0, 0))[0], image.getpixel((0, 0))[0])
        self.assertEqual(image.getpixel((0, 0)), (200, 200, 200))


if __name__ == "__main__":
    unittest.main()
