"""SCUNet 降噪引擎与一键脚本模型清单测试。"""

import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.denoise_engine import DEFAULT_MODEL_PATH, Denoiser, denoise  # noqa: E402
from tools import setup_ai  # noqa: E402

RUN_REAL = os.environ.get("AURORAMATE_RUN_DENOISE_TEST") == "1"


def noisy_scene(w=128, h=128, sigma=18.0, seed=3):
    img = Image.new("RGB", (w, h), (110, 140, 180))
    d = ImageDraw.Draw(img)
    d.rectangle((w // 5, h // 5, w * 4 // 5, h * 4 // 5), fill=(225, 185, 60))
    clean = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noisy = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, 255).astype(np.uint8)
    return clean, Image.fromarray(noisy, "RGB")


class DenoiseTests(unittest.TestCase):
    def test_strength_zero_identity(self):
        clean, noisy = noisy_scene(64, 64)
        out = Denoiser().denoise(noisy, 0)
        self.assertEqual(out.size, noisy.size)
        self.assertTrue(np.array_equal(np.asarray(out), np.asarray(noisy)))

    def test_strength_clamped(self):
        clean, noisy = noisy_scene(64, 64)
        self.assertTrue(np.array_equal(
            np.asarray(Denoiser().denoise(noisy, -10)), np.asarray(noisy)
        ))

    def test_setup_ai_includes_scunet_model(self):
        spec = setup_ai.MODELS.get("scunet_color_real_psnr.onnx")
        self.assertIsNotNone(spec)
        self.assertEqual(
            spec["sha256"],
            "491954851e54f935009918d5ccd4dde2d22e930da3c251877ebdafa2c204bcf9",
        )
        self.assertTrue(all(u.startswith("https://") for u in spec["urls"]))

    @unittest.skipUnless(RUN_REAL, "需 AURORAMATE_RUN_DENOISE_TEST=1 开启真实模型推理")
    def test_real_model_reduces_noise(self):
        self.assertTrue(os.path.isfile(DEFAULT_MODEL_PATH))
        clean, noisy = noisy_scene(128, 128)
        progress = []
        out = denoise(noisy, 100, progress=lambda d, t: progress.append((d, t)))
        self.assertEqual(out.size, noisy.size)
        before = float(np.abs(np.asarray(noisy, dtype=np.float32) - clean).mean())
        after = float(np.abs(np.asarray(out, dtype=np.float32) - clean).mean())
        self.assertLess(after, before * 0.5)
        self.assertTrue(progress)
        self.assertEqual(progress[-1][0], progress[-1][1])

    @unittest.skipUnless(RUN_REAL, "需 AURORAMATE_RUN_DENOISE_TEST=1 开启真实模型推理")
    def test_partial_strength_blends(self):
        clean, noisy = noisy_scene(96, 96)
        out50 = denoise(noisy, 50)
        out100 = denoise(noisy, 100)
        err50 = float(np.abs(np.asarray(out50, dtype=np.float32) - clean).mean())
        err100 = float(np.abs(np.asarray(out100, dtype=np.float32) - clean).mean())
        self.assertLessEqual(err100, err50 + 0.5)


if __name__ == "__main__":
    unittest.main()
