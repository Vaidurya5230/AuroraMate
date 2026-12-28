"""AI 超分（Real-ESRGAN x4plus）引擎测试。

默认只跑不加载模型的快速测试；真实推理需要显式设置环境变量：
    AURORAMATE_RUN_SR_TEST=1 python -m unittest tests.test_upscale -v
"""

import os
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai.upscale_engine import Upscaler, DEFAULT_MODEL_PATH  # noqa: E402


class UpscalerFastTest(unittest.TestCase):
    def test_availability_checks_model_path(self):
        engine = Upscaler(model_path=os.path.join(ROOT, "ai", "models", "不存在.onnx"))
        self.assertFalse(engine.available())

    def test_invalid_scale(self):
        engine = Upscaler(model_path="不存在.onnx")
        with self.assertRaises(ValueError):
            engine.upscale(Image.new("RGB", (8, 8)), scale=3)

    def test_too_small_image(self):
        engine = Upscaler(model_path="不存在.onnx")
        with self.assertRaises(ValueError):
            engine.upscale(Image.new("RGB", (2, 2)), scale=4)


class UpscalerModelTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("AURORAMATE_RUN_SR_TEST") == "1",
        "真实推理测试默认跳过；设置 AURORAMATE_RUN_SR_TEST=1 开启",
    )
    def test_scale_and_original_unchanged(self):
        engine = Upscaler()
        if not engine.available():
            self.skipTest("缺少 x4plus 模型或 onnxruntime")
        image = Image.new("RGB", (96, 80), (30, 90, 160))
        before = np.array(image)
        progress = []
        out = engine.upscale(image, scale=2, progress=lambda d, t: progress.append((d, t)))
        self.assertEqual(out.size, (192, 160))
        self.assertEqual(out.mode, "RGB")
        np.testing.assert_array_equal(np.array(image), before)
        self.assertTrue(progress)
        self.assertEqual(progress[-1][0], progress[-1][1])

    @unittest.skipUnless(
        os.environ.get("AURORAMATE_RUN_SR_TEST") == "1",
        "真实推理测试默认跳过；设置 AURORAMATE_RUN_SR_TEST=1 开启",
    )
    def test_tiled_output_matches_full_inference(self):
        try:
            import torch  # noqa: F401  让 CUDA DLL 进入搜索路径
            import onnxruntime as ort
        except ImportError:
            self.skipTest("缺少 torch 或 onnxruntime")

        engine = Upscaler()
        if not engine.available():
            self.skipTest("缺少 x4plus 模型")
        image = Image.new("RGB", (300, 240), (20, 40, 80))
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.InferenceSession(DEFAULT_MODEL_PATH, opts, providers=providers)
        x = np.asarray(image, np.float32)[None].transpose(0, 3, 1, 2) / 255.0
        full = session.run(None, {"input": x})[0][0].transpose(1, 2, 0)
        full = np.clip(full * 255.0, 0, 255).astype(np.uint8)

        tiled = np.asarray(engine.upscale(image, scale=4))
        diff = np.abs(full.astype(np.int16) - tiled.astype(np.int16))
        self.assertLess(float(diff.mean()), 1.0)
        self.assertLessEqual(int(diff.max()), 12)


if __name__ == "__main__":
    unittest.main()
