"""一键启用 AI 脚本的纯逻辑测试（不触发真实安装或下载）。"""

import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import setup_ai  # noqa: E402


class SetupAiTests(unittest.TestCase):
    def test_sha256_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"AuroraMate")
            path = f.name
        try:
            self.assertEqual(
                setup_ai.sha256_file(path),
                hashlib.sha256(b"AuroraMate").hexdigest(),
            )
        finally:
            os.remove(path)

    def test_model_specs_have_valid_sha256_and_urls(self):
        for name, spec in setup_ai.MODELS.items():
            self.assertTrue(name.endswith(".onnx"))
            self.assertEqual(len(spec["sha256"]), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in spec["sha256"]))
            self.assertTrue(spec["urls"])
            self.assertTrue(all(u.startswith("https://") for u in spec["urls"]))

    def test_read_ai_packages_excludes_onnxruntime(self):
        packages = setup_ai.read_ai_packages()
        self.assertTrue(packages)
        self.assertFalse(any(p.lower().startswith("onnxruntime") for p in packages))
        self.assertTrue(any(p.startswith("torch") for p in packages))

    def test_download_model_skips_verified_file(self):
        name, spec = next(iter(setup_ai.MODELS.items()))
        original = setup_ai.MODELS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            setup_ai.MODELS_DIR = tmp
            try:
                target = os.path.join(tmp, name)
                with open(target, "wb") as f:
                    f.write(b"fake verified model")
                setup_ai.MODELS[name] = dict(spec, sha256=hashlib.sha256(b"fake verified model").hexdigest())
                self.assertTrue(setup_ai.download_model(name, setup_ai.MODELS[name]))
            finally:
                setup_ai.MODELS_DIR = original
                setup_ai.MODELS[name] = spec

    def test_download_model_rejects_wrong_hash_without_network(self):
        name, spec = next(iter(setup_ai.MODELS.items()))
        original = setup_ai.MODELS_DIR
        with tempfile.TemporaryDirectory() as tmp:
            setup_ai.MODELS_DIR = tmp
            try:
                bad = dict(spec, urls=["http://127.0.0.1:1/unreachable.onnx"])
                # 不存在的本地文件且 URL 不可达，应返回 False 而不是抛异常
                self.assertFalse(setup_ai.download_model(name, bad))
            finally:
                setup_ai.MODELS_DIR = original


if __name__ == "__main__":
    unittest.main()
