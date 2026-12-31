"""直方图模块回归测试（标准库 unittest，零依赖）。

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

from engine.histogram import compute_histogram, smooth_histogram  # noqa: E402


class HistogramTest(unittest.TestCase):

    def test_shape_and_total(self):
        img = Image.new("RGB", (10, 10), (0, 0, 0))
        h = compute_histogram(img)
        self.assertEqual(h.shape, (3, 256))
        self.assertEqual(int(h[0, 0]), 100, "100 个纯黑像素应落在 0 号 bin")

    def test_channel_separation(self):
        """一张纯红图：R 通道全在 255，G/B 通道全在 0。"""
        img = Image.new("RGB", (10, 10), (255, 0, 0))
        h = compute_histogram(img)
        self.assertEqual(int(h[0, 255]), 100)
        self.assertEqual(int(h[1, 0]), 100)
        self.assertEqual(int(h[2, 0]), 100)
        self.assertEqual(int(h[0, 0]), 0)

    def test_each_channel_sums_to_pixel_count(self):
        arr = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(3, 4, 3)
        img = Image.fromarray(arr.astype(np.uint8), "RGB")
        h = compute_histogram(img)
        for ch in range(3):
            self.assertEqual(int(h[ch].sum()), 12, f"通道 {ch} 总数不对")

    def test_original_intact(self):
        img = Image.new("RGB", (5, 5), (128, 128, 128))
        before = img.tobytes()
        compute_histogram(img)
        self.assertEqual(img.tobytes(), before)


class SmoothHistogramTest(unittest.TestCase):
    """显示层平滑：压掉调色后空洞 bin 造成的梳齿毛刺，不改变原始统计。"""

    def test_shape_preserved_for_1d_and_2d(self):
        raw = np.zeros(256)
        raw[100:110] = 50
        self.assertEqual(smooth_histogram(raw).shape, (256,))
        rgb = np.stack([raw, raw, raw])
        out = smooth_histogram(rgb, sigma=3.0)
        self.assertEqual(out.shape, (3, 256))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(float(out.sum()), float(rgb.sum()), delta=rgb.sum() * 0.01)

    def test_comb_spikes_are_smoothed(self):
        comb = np.zeros(256)
        comb[::4] = 100.0  # 每隔 4 档出现一个尖峰（调色后常见的梳齿）
        raw_rough = float(np.abs(np.diff(comb)).sum())
        smooth = smooth_histogram(comb, sigma=3.0)
        smooth_rough = float(np.abs(np.diff(smooth)).sum())
        self.assertLess(smooth_rough, raw_rough * 0.2, "毛刺应被显著抹平")
        self.assertGreater(float(smooth.min()), 1.0, "空洞 bin 应被邻域填平")
        self.assertLess(float(smooth.max()), 100.0, "尖峰应被削平")

    def test_zero_sigma_is_copy(self):
        raw = np.array([0.0, 4.0, 0.0])
        out = smooth_histogram(raw, sigma=0)
        self.assertTrue(np.array_equal(out, raw))
        self.assertIsNot(out, raw)

    def test_original_intact_for_2d(self):
        raw = np.zeros((3, 256))
        raw[:, 128] = 10
        before = raw.copy()
        smooth_histogram(raw)
        self.assertTrue(np.array_equal(raw, before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
