"""色阶 + 曲线合并查找表测试（标准库 unittest）。"""

import os
import sys
import unittest

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.curves import apply_curves  # noqa: E402
from engine.levels import apply_levels  # noqa: E402
from engine.pipeline import apply_pipeline  # noqa: E402
from engine.tone_lut import apply_tone_lut, combined_tone_lut  # noqa: E402


def gradient_image():
    arr = np.arange(0, 256 * 3 * 4, dtype=np.uint16).reshape(4, 768) % 256
    arr = arr.astype(np.uint8).reshape(4, 256, 3)
    return Image.fromarray(arr, "RGB")


class CombinedToneLutTest(unittest.TestCase):
    def test_identity_returns_none(self):
        self.assertIsNone(combined_tone_lut(None, None))
        self.assertIsNone(combined_tone_lut([0, 255, 100, 0, 255], {"master": [[0, 0], [1, 1]]}))

    def test_levels_and_curves_match_sequential_exactly(self):
        img = gradient_image()
        levels = [20, 220, 130, 10, 245]
        curves = {
            "master": [[0.0, 0.0], [0.25, 0.18], [0.6, 0.7], [1.0, 1.0]],
            "red": [[0.0, 0.0], [0.4, 0.5], [1.0, 1.0]],
            "blue": [[0.0, 0.0], [0.3, 0.22], [1.0, 1.0]],
            "green": [[0.0, 0.0], [0.7, 0.62], [1.0, 1.0]],
        }
        expected = apply_curves(apply_levels(img, levels), curves)
        lut = combined_tone_lut(levels, curves)
        self.assertIsNotNone(lut)
        self.assertEqual(lut.shape, (3, 256))
        self.assertEqual(lut.dtype, np.uint8)
        actual = apply_tone_lut(img, lut)
        self.assertTrue(
            np.array_equal(np.asarray(expected), np.asarray(actual)),
            "合并 LUT 结果应与逐层应用逐像素一致",
        )

    def test_curves_only_matches_apply_curves(self):
        img = gradient_image()
        curves = {"master": [[0.0, 0.0], [0.5, 0.6], [1.0, 1.0]], "blue": [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]]}
        expected = apply_curves(img, curves)
        actual = apply_tone_lut(img, combined_tone_lut(None, curves))
        self.assertTrue(np.array_equal(np.asarray(expected), np.asarray(actual)))

    def test_cached_between_calls(self):
        a = combined_tone_lut([10, 240, 120, 0, 255], None)
        b = combined_tone_lut([10, 240, 120, 0, 255], None)
        self.assertIs(a, b)
        self.assertFalse(a.flags.writeable)

    def test_pipeline_uses_combined_tone_lut(self):
        img = gradient_image()
        params = {
            "adjust": [10, 20, 10, 5, 0],
            "tones": [5, 10, -5, 4, -3],
            "local": [0, 0, 0, 0, 0],
            "filter": None,
            "hsl": [0] * 24,
            "wb_gains": None,
            "effects": [0, 50, 50, 0, 2, 0],
            "extra": {"levels": [15, 230, 110, 5, 250], "curves": {"master": [[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]]}},
        }
        out = apply_pipeline(img, params)
        self.assertEqual(out.size, img.size)
        # 与"先套用不含色阶曲线的管线，再手动套用合并 LUT"应一致
        params_raw = dict(params, extra={})
        base = apply_pipeline(img, params_raw)
        lut = combined_tone_lut(params["extra"]["levels"], params["extra"]["curves"])
        from engine.tone_lut import apply_tone_lut as apply_lut
        self.assertTrue(
            np.array_equal(np.asarray(out), np.asarray(apply_lut(base, lut)))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
