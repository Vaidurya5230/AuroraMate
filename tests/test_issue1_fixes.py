"""Issue #1 修复回归：RAW 色域转换、渲染管线空算短路、AI 会话复用。"""

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import engine.pipeline as pipeline  # noqa: E402
from engine import raw  # noqa: E402


def identity_params():
    return {
        "adjust": [0, 0, 0, 0, 0],
        "tones": [0, 0, 0, 0, 0],
        "local": [0, 0, 0, 0, 0],
        "filter": None,
        "hsl": [0] * 24,
        "wb_gains": None,
        "effects": [0, 50, 50, 0, 2, 0],
        "extra": None,
    }


class RawColorConversionTest(unittest.TestCase):
    def test_white_maps_to_neutral_srgb(self):
        linear = np.ones((2, 2, 3), dtype=np.float32)
        out = raw._ap0_to_srgb(linear)
        np.testing.assert_allclose(out, 1.0, atol=2e-3)

    def test_saturated_red_is_red_and_negative_clipped(self):
        red = np.zeros((1, 1, 3), dtype=np.float32)
        red[..., 0] = 1.0
        out = raw._ap0_to_srgb(red)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertGreater(float(out[0, 0, 0]), 1.0)
        self.assertGreater(float(out[0, 0, 0]), float(out[0, 0, 1]))

    def test_matrix_preserves_monotonic_gray(self):
        gray = np.linspace(0.0, 1.0, 8, dtype=np.float32).reshape(2, 4, 1)
        out = raw._ap0_to_srgb(np.repeat(gray, 3, axis=2))
        flat = out[..., 0].reshape(-1)
        self.assertTrue(np.all(np.diff(flat) >= -1e-6))
        # 灰度各通道一致
        np.testing.assert_allclose(out[..., 0], out[..., 1], atol=2e-3)
        np.testing.assert_allclose(out[..., 1], out[..., 2], atol=2e-3)


class PipelineSkipZeroTest(unittest.TestCase):
    def test_zero_params_do_not_call_adjust_functions(self):
        img = Image.new("RGB", (12, 8), (100, 120, 140))
        with patch.object(pipeline, "adjust_brightness", wraps=pipeline.adjust_brightness) as fb, \
                patch.object(pipeline, "adjust_contrast", wraps=pipeline.adjust_contrast) as fc, \
                patch.object(pipeline, "adjust_saturation", wraps=pipeline.adjust_saturation) as fs, \
                patch.object(pipeline, "adjust_temperature", wraps=pipeline.adjust_temperature) as ft, \
                patch.object(pipeline, "adjust_sharpness", wraps=pipeline.adjust_sharpness) as fsh, \
                patch.object(pipeline, "adjust_tones", wraps=pipeline.adjust_tones) as ftones:
            out = pipeline.apply_pipeline(img, identity_params())
            for fn in (fb, fc, fs, ft, fsh, ftones):
                self.assertEqual(fn.call_count, 0)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(img)))

    def test_nonzero_params_still_called(self):
        img = Image.new("RGB", (12, 8), (100, 120, 140))
        params = identity_params()
        params["adjust"][0] = 25
        params["tones"][2] = 10
        out = pipeline.apply_pipeline(img, params)
        arr = np.asarray(out)
        self.assertFalse(np.array_equal(arr, np.asarray(img)))
        self.assertGreater(int(arr.mean()), 100)


class AiSessionReuseTest(unittest.TestCase):
    def test_engine_getters_return_shared_instances(self):
        import ai.denoise_engine as dn
        import ai.inpaint_engine as inp
        import ai.outpaint_engine as out
        import ai.upscale_engine as up

        self.assertIs(inp.get_inpainter(), inp.get_inpainter())
        self.assertIs(up.get_upscaler(), up.get_upscaler())
        self.assertIs(dn.get_denoiser(), dn.get_denoiser())
        self.assertIs(out.get_outpainter(), out.get_outpainter())
        # AI 扩图默认与 AI 消除共用同一个 LaMa 会话
        self.assertIs(out.get_outpainter()._inpainter, inp.get_inpainter())
        self.assertIs(dn.denoise, dn.denoise)

    def test_workers_use_shared_getters(self):
        import inspect
        import app.ai_workers as workers

        source = inspect.getsource(workers)
        for name in ("get_inpainter", "get_outpainter", "get_upscaler", "get_denoiser"):
            self.assertIn(name, source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
