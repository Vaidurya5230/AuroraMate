"""AI 消除（LaMa）引擎测试。

默认只跑不需要模型的快速测试；真实推理测试需要显式设置环境变量：
    AURORAMATE_RUN_LAMA_TEST=1 python -m unittest tests.test_inpaint -v
这样日常回归不会被十几秒的模型加载拖慢。
"""

import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.inpaint_engine import Inpainter, mask_to_float  # noqa: E402


class MaskConversionTest(unittest.TestCase):
    def test_binary_array_stays_zero_one(self):
        arr = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        out = mask_to_float(arr)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, arr)

    def test_255_array_is_scaled(self):
        arr = np.array([[0, 255], [128, 255]], dtype=np.uint8)
        out = mask_to_float(arr)
        self.assertAlmostEqual(float(out[0, 1]), 1.0)
        self.assertAlmostEqual(float(out[1, 0]), 128 / 255.0, places=5)

    def test_pil_mask(self):
        mask = Image.new("L", (4, 3), 255)
        out = mask_to_float(mask)
        self.assertEqual(out.shape, (3, 4))
        self.assertTrue(np.all(out == 1.0))

    def test_rgb_array_uses_first_channel(self):
        arr = np.zeros((2, 2, 3), dtype=np.uint8)
        arr[0, 0] = (255, 0, 0)
        out = mask_to_float(arr)
        self.assertAlmostEqual(float(out[0, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 1]), 0.0)


class InpainterFastTest(unittest.TestCase):
    def test_availability_checks_model_path_only(self):
        engine = Inpainter(model_path=os.path.join(ROOT, "ai", "models", "不存在.onnx"))
        self.assertFalse(engine.available())

    def test_empty_mask_returns_independent_copy_without_loading_model(self):
        engine = Inpainter(model_path=os.path.join(ROOT, "ai", "models", "不存在.onnx"))
        image = Image.new("RGB", (8, 6), (30, 60, 90))
        out = engine.inpaint(image, Image.new("L", (8, 6), 0))
        self.assertIsNot(out, image)
        self.assertEqual(out.size, image.size)
        self.assertEqual(out.getpixel((4, 3)), image.getpixel((4, 3)))
        self.assertEqual(image.getpixel((4, 3)), (30, 60, 90))

    def test_mask_size_mismatch(self):
        engine = Inpainter(model_path=os.path.join(ROOT, "ai", "models", "不存在.onnx"))
        image = Image.new("RGB", (8, 6), (0, 0, 0))
        mask = Image.new("L", (6, 8), 0)
        with self.assertRaises(ValueError):
            engine.inpaint(image, mask)


class InpainterModelTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("AURORAMATE_RUN_LAMA_TEST") == "1",
        "真实推理测试默认跳过；设置 AURORAMATE_RUN_LAMA_TEST=1 开启",
    )
    def test_outside_mask_is_byte_identical(self):
        engine = Inpainter()
        if not engine.available():
            self.skipTest("缺少 LaMa 模型或 onnxruntime")

        image = Image.new("RGB", (120, 90), (110, 160, 210))
        mask = Image.new("L", image.size, 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mask).rectangle((40, 25, 75, 60), fill=255)
        before = np.asarray(image).copy()

        out = engine.inpaint(image, mask)
        after = np.asarray(out)
        marked = np.asarray(mask) > 127
        np.testing.assert_array_equal(after[~marked], before[~marked])
        self.assertTrue(np.any(after[marked] != before[marked]))
        np.testing.assert_array_equal(np.asarray(image), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
