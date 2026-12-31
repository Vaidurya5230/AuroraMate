"""蒙版模块回归测试（标准库 unittest，零依赖）。

覆盖渐变方向、画笔累积/擦除、按蒙版混合。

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

from engine.mask import (
    apply_mask,
    linear_gradient_mask,
    paint_on_mask,
    polygon_mask,
    radial_gradient_mask,
)


class GradientMaskTest(unittest.TestCase):

    def test_linear_left_to_right(self):
        """从左到右：左端 0、右端 1。"""
        m = linear_gradient_mask((10, 10), (0, 0), (9, 0))
        self.assertAlmostEqual(m[0, 0], 0.0, places=5)
        self.assertAlmostEqual(m[0, 9], 1.0, places=5)
        self.assertAlmostEqual(m[5, 4], 4 / 9, places=5)

    def test_linear_invert(self):
        m = linear_gradient_mask((10, 10), (0, 0), (9, 0), invert=True)
        self.assertAlmostEqual(m[0, 0], 1.0, places=5)
        self.assertAlmostEqual(m[0, 9], 0.0, places=5)

    def test_linear_vertical_is_uniform(self):
        m = linear_gradient_mask((10, 10), (5, 0), (5, 9))
        self.assertAlmostEqual(m[0, 5], 0.0, places=5)
        self.assertAlmostEqual(m[9, 5], 1.0, places=5)
        np.testing.assert_allclose(m[:, 5], np.linspace(0, 1, 10), atol=1e-5)

    def test_radial_center_white_edge_black(self):
        m = radial_gradient_mask((21, 21), (10, 10), 10, feather=0.5)
        self.assertGreater(m[10, 10], 0.99, "中心应最白")
        self.assertAlmostEqual(m[0, 0], 0.0, places=5, msg="角落应最黑")

    def test_zero_length_linear(self):
        m = linear_gradient_mask((10, 10), (5, 5), (5, 5))
        self.assertTrue(np.all(m == 0))


class PaintMaskTest(unittest.TestCase):

    def test_paint_center_and_max_accumulate(self):
        m = np.zeros((21, 21), dtype=np.float32)
        paint_on_mask(m, 10, 10, 5, hardness=1.0)
        self.assertAlmostEqual(m[10, 10], 1.0, places=5)
        self.assertEqual(m[0, 0], 0.0)
        before = m[10, 10]
        paint_on_mask(m, 10, 10, 5, hardness=1.0)
        self.assertAlmostEqual(m[10, 10], before, places=5, msg="重复涂抹不应溢出")

    def test_erase_reduces_mask(self):
        m = np.ones((21, 21), dtype=np.float32)
        paint_on_mask(m, 10, 10, 5, hardness=1.0, erase=True)
        self.assertAlmostEqual(m[10, 10], 0.0, places=5)
        self.assertAlmostEqual(m[0, 0], 1.0, places=5, msg="笔刷外应保持不变")

    def test_hardness_controls_transition_width(self):
        soft = np.zeros((41, 41), dtype=np.float32)
        hard = np.zeros((41, 41), dtype=np.float32)
        paint_on_mask(soft, 20, 20, 10, hardness=0.0)
        paint_on_mask(hard, 20, 20, 10, hardness=0.9)
        # 中心都应为满值
        self.assertAlmostEqual(float(soft[20, 20]), 1.0, places=3)
        self.assertAlmostEqual(float(hard[20, 20]), 1.0, places=3)
        # 距中心 8px（0.8 半径）处，高硬度仍接近满值，低硬度已明显衰减
        self.assertGreater(float(hard[20, 28]), 0.95)
        self.assertLess(float(soft[20, 28]), 0.3)
        # 半径外都应衰减到 0（边缘 dist >= 1）
        self.assertEqual(float(soft[20, 30]), 0.0)
        self.assertEqual(float(hard[20, 30]), 0.0)

    def test_paint_out_of_bounds_safe(self):
        m = np.zeros((10, 10), dtype=np.float32)
        paint_on_mask(m, -5, -5, 3)
        self.assertTrue(np.all(m >= 0) and np.all(m <= 1))


class PolygonMaskTest(unittest.TestCase):
    def test_polygon_fills_inside_and_leaves_outside(self):
        pts = [(2, 2), (18, 2), (18, 18), (2, 18)]
        m = polygon_mask((21, 21), pts)
        self.assertAlmostEqual(float(m[10, 10]), 1.0, places=5)
        self.assertAlmostEqual(float(m[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(m[20, 20]), 0.0, places=5)

    def test_fewer_than_three_points_is_empty(self):
        m = polygon_mask((10, 10), [(1, 1), (5, 5)])
        self.assertTrue(np.all(m == 0))

    def test_feather_softens_edges(self):
        pts = [(2, 2), (18, 2), (18, 18), (2, 18)]
        sharp = polygon_mask((21, 21), pts)
        soft = polygon_mask((21, 21), pts, feather=1.5)
        self.assertAlmostEqual(float(soft[10, 10]), 1.0, places=2)
        self.assertGreater(float(soft[1, 10]), 0.0)
        self.assertLess(float(soft[2, 10]), float(sharp[2, 10]))
        self.assertGreater(float(soft[2, 10]), float(soft[1, 10]))
        self.assertLess(float(soft[0, 10]), float(soft[1, 10]))


class ApplyMaskTest(unittest.TestCase):

    def test_full_mask_returns_adjusted(self):
        orig = Image.new("RGB", (4, 4), (0, 0, 0))
        adj = Image.new("RGB", (4, 4), (255, 255, 255))
        m = np.ones((4, 4), dtype=np.float32)
        out = apply_mask(orig, adj, m)
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_empty_mask_returns_original(self):
        orig = Image.new("RGB", (4, 4), (0, 0, 0))
        adj = Image.new("RGB", (4, 4), (255, 255, 255))
        m = np.zeros((4, 4), dtype=np.float32)
        out = apply_mask(orig, adj, m)
        self.assertEqual(out.getpixel((0, 0)), (0, 0, 0))

    def test_half_mask_blends(self):
        orig = Image.new("RGB", (4, 4), (0, 0, 0))
        adj = Image.new("RGB", (4, 4), (200, 200, 200))
        m = np.full((4, 4), 0.5, dtype=np.float32)
        out = apply_mask(orig, adj, m)
        self.assertAlmostEqual(out.getpixel((0, 0))[0], 100, delta=1)

    def test_originals_intact(self):
        orig = Image.new("RGB", (4, 4), (0, 0, 0))
        adj = Image.new("RGB", (4, 4), (255, 255, 255))
        apply_mask(orig, adj, np.ones((4, 4), dtype=np.float32))
        self.assertEqual(orig.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(adj.getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main(verbosity=2)
