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

from engine.histogram import compute_histogram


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
