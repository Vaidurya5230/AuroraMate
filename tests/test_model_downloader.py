"""独立 AI 模型下载器逻辑测试（不访问网络）。"""

import hashlib
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import model_downloader as md  # noqa: E402


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


class ModelDownloaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.spec = {
            "sha256": hashlib.sha256(b"fake-model-bytes").hexdigest(),
            "size_mb": 1,
            "urls": ["https://example.com/a.onnx?download=true",
                     "https://example.com/b.onnx?download=true"],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_catalog_matches_setup_ai(self):
        self.assertEqual(set(md.MODELS), {
            "lama_fp32.onnx", "realesrgan_x4plus.onnx", "scunet_color_real_psnr.onnx",
            "depth_anything_v2_small.onnx",
        })
        for name, spec in md.MODELS.items():
            self.assertEqual(len(spec["sha256"]), 64, name)
            self.assertTrue(all(u.startswith("https://") for u in spec["urls"]), name)

    def test_default_dir_inference(self):
        with tempfile.TemporaryDirectory() as base:
            os.makedirs(os.path.join(base, "ai"))
            self.assertEqual(md.default_models_dir(base),
                             os.path.join(os.path.abspath(base), "ai", "models"))
        with tempfile.TemporaryDirectory() as parent:
            tools = os.path.join(parent, "tools")
            os.makedirs(tools)
            self.assertEqual(md.default_models_dir(tools),
                             os.path.join(os.path.abspath(parent), "ai", "models"))

    def test_existing_valid_model_is_skipped(self):
        dest = os.path.join(self.dir, "tiny.onnx")
        with open(dest, "wb") as f:
            f.write(b"fake-model-bytes")
        logs = []
        with patch.object(md.urllib.request, "urlopen", side_effect=AssertionError("不应联网")):
            ok, reason = md.download_model("tiny.onnx", self.spec, self.dir, log=logs.append)
        self.assertTrue(ok)
        self.assertEqual(reason, "已就绪")
        self.assertTrue(any("跳过下载" in m for m in logs))

    def test_bad_checksum_triggers_redownload(self):
        dest = os.path.join(self.dir, "tiny.onnx")
        with open(dest, "wb") as f:
            f.write(b"corrupted")
        calls = []
        def fake_urlopen(req, timeout=90):
            calls.append(req.full_url)
            return FakeResponse(b"fake-model-bytes")
        with patch.object(md.urllib.request, "urlopen", side_effect=fake_urlopen):
            ok, reason = md.download_model("tiny.onnx", self.spec, self.dir)
        self.assertTrue(ok)
        self.assertEqual(reason, "下载完成")
        self.assertEqual(len(calls), 1)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), b"fake-model-bytes")
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_failed_downloads_clean_part_file(self):
        def fake_urlopen(req, timeout=90):
            raise OSError("network down")
        logs = []
        with patch.object(md.urllib.request, "urlopen", side_effect=fake_urlopen):
            ok, reason = md.download_model("tiny.onnx", self.spec, self.dir, log=logs.append)
        self.assertFalse(ok)
        self.assertIn("network down", reason)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "tiny.onnx.part")))
        self.assertEqual(len([m for m in logs if "下载失败" in m]), 2)


if __name__ == "__main__":
    unittest.main()
