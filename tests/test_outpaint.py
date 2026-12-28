"""AI 扩图（LaMa）引擎测试。

默认只跑不加载模型的快速测试；真实推理测试需要显式设置环境变量：
    AURORAMATE_RUN_OUTPAINT_TEST=1 python -m unittest tests.test_outpaint -v
"""

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.outpaint_engine import (  # noqa: E402
    Outpainter,
    expand_padding,
    pad_mask,
)


class _FakeInpainter:
    """不加载模型，记录入参并返回纯色结果，用于验证几何和融合。"""

    def __init__(self, fill=(200, 100, 50)):
        self.fill = fill
        self.calls = []

    def available(self):
        return True

    def inpaint(self, image, mask):
        self.calls.append((image.size, np.asarray(mask).copy()))
        arr = np.empty((image.height, image.width, 3), dtype=np.uint8)
        arr[:] = self.fill
        return Image.fromarray(arr, "RGB")


class OutpaintGeometryTest(unittest.TestCase):
    def test_expand_padding_rounds_each_side(self):
        self.assertEqual(expand_padding(800, 600, 0.2), (160, 120))
        self.assertEqual(expand_padding(64, 48, 0.2), (13, 10))
        self.assertEqual(expand_padding(1, 1, 0.1), (1, 1))

    def test_invalid_ratio_or_size(self):
        for ratio in (0, -0.1, 1.1):
            with self.assertRaises(ValueError):
                expand_padding(100, 80, ratio)
        with self.assertRaises(ValueError):
            expand_padding(0, 80, 0.2)

    def test_pad_mask_keeps_center_and_zeros_border(self):
        mask = np.zeros((6, 8), dtype=np.float32)
        mask[1:4, 2:5] = 1.0
        out = pad_mask(mask, 3, 2)
        self.assertEqual(out.shape, (10, 14))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(out[:2] == 0))
        self.assertTrue(np.all(out[-2:] == 0))
        self.assertTrue(np.all(out[:, :3] == 0))
        self.assertTrue(np.all(out[:, -3:] == 0))
        np.testing.assert_array_equal(out[2:8, 3:11], mask)

    def test_pad_mask_accepts_255_and_rgb(self):
        mask = np.zeros((4, 5, 3), dtype=np.uint8)
        mask[1:3, 1:4] = 255
        out = pad_mask(mask, 1, 1)
        self.assertEqual(out.shape, (6, 7))
        self.assertAlmostEqual(float(out[0, 0]), 0.0)
        self.assertAlmostEqual(float(out[2, 2]), 1.0)


class OutpaintFastTest(unittest.TestCase):
    def test_outpaint_expands_and_preserves_center(self):
        src = Image.new("RGB", (40, 30), (10, 20, 30))
        ImageDraw.Draw(src).rectangle((8, 6, 30, 20), fill=(220, 180, 40))
        before = np.asarray(src).copy()
        fake = _FakeInpainter((200, 100, 50))
        engine = Outpainter(inpainter=fake)

        out = engine.outpaint(src, 0.25)
        pad_x, pad_y = expand_padding(40, 30, 0.25)
        self.assertEqual(out.size, (40 + pad_x * 2, 30 + pad_y * 2))
        self.assertEqual(out.mode, "RGB")

        arr = np.asarray(out)
        # 中心原图逐像素不变
        np.testing.assert_array_equal(
            arr[pad_y:pad_y + 30, pad_x:pad_x + 40], before
        )
        # 远处外圈直接采用模型补全结果
        self.assertEqual(tuple(arr[0, 0]), (200, 100, 50))
        # 原图本身不被修改
        np.testing.assert_array_equal(np.asarray(src), before)
        # 传给模型的是完整扩展画布，蒙版只标记外圈
        (size, mask) = fake.calls[0]
        self.assertEqual(size, out.size)
        self.assertEqual(mask.shape, (out.height, out.width))
        self.assertEqual(mask[pad_y:pad_y + 30, pad_x:pad_x + 40].sum(), 0.0)
        self.assertEqual(
            float(mask.sum()), float(out.width * out.height - 40 * 30)
        )

    def test_available_delegates_to_inpainter(self):
        self.assertTrue(Outpainter(inpainter=_FakeInpainter()).available())


class OutpaintModelTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("AURORAMATE_RUN_OUTPAINT_TEST") == "1",
        "真实推理测试默认跳过；设置 AURORAMATE_RUN_OUTPAINT_TEST=1 开启",
    )
    def test_real_outpaint_expands_and_preserves_center(self):
        engine = Outpainter()
        if not engine.available():
            self.skipTest("缺少 LaMa 模型或 onnxruntime")

        image = Image.new("RGB", (64, 48), (60, 110, 160))
        ImageDraw.Draw(image).rectangle((20, 14, 44, 32), fill=(220, 180, 40))
        before = np.asarray(image).copy()
        out = engine.outpaint(image, 0.2)
        pad_x, pad_y = expand_padding(64, 48, 0.2)
        self.assertEqual(out.size, (64 + pad_x * 2, 48 + pad_y * 2))
        after = np.asarray(out)
        np.testing.assert_array_equal(
            after[pad_y:pad_y + 48, pad_x:pad_x + 64], before
        )
        ring = np.ones((out.height, out.width), dtype=bool)
        ring[pad_y:pad_y + 48, pad_x:pad_x + 64] = False
        self.assertTrue(np.any(after[ring] != 0))
        np.testing.assert_array_equal(np.asarray(image), before)


if __name__ == "__main__":
    unittest.main()
