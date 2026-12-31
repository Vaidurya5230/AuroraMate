"""打包版 AI 安装器下载逻辑测试：断点续传、取消保留 .part、完成校验。"""

import hashlib
import io
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import ai_installer  # noqa: E402


class FakeResponse:
    def __init__(self, chunks, status=200, headers=None):
        self._chunks = list(chunks)
        self.status = status
        self.headers = headers or {}

    def read(self, _n):
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class DownloadFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = os.path.join(self.tmp.name, "model.onnx")
        self._orig_urlopen = ai_installer.urllib.request.urlopen

    def tearDown(self):
        ai_installer.urllib.request.urlopen = self._orig_urlopen
        self.tmp.cleanup()

    def test_cancel_keeps_part_file_for_resume(self):
        flag = {"cancel": False}
        ai_installer.urllib.request.urlopen = lambda req, timeout=90: FakeResponse(
            [b"abc", b"def"], headers={"Content-Length": "6"}
        )

        def on_progress(done, total):
            if done:
                flag["cancel"] = True

        with self.assertRaises(ai_installer.InstallCancelled):
            ai_installer.download_file(
                "http://example.com/m", self.dest, "", on_progress=on_progress,
                should_cancel=lambda: flag["cancel"],
            )
        self.assertFalse(os.path.exists(self.dest))
        part = self.dest + ".part"
        self.assertTrue(os.path.isfile(part))
        with open(part, "rb") as f:
            self.assertEqual(f.read(), b"abc")

    def test_resume_sends_range_and_appends(self):
        with open(self.dest + ".part", "wb") as f:
            f.write(b"abc")
        seen = {}

        def fake_urlopen(req, timeout=90):
            seen["range"] = req.get_header("Range")
            return FakeResponse(
                [b"def"], status=206,
                headers={"Content-Range": "bytes 3-5/6"},
            )

        ai_installer.urllib.request.urlopen = fake_urlopen
        payload = b"abcdef"
        ai_installer.download_file(
            "http://example.com/m", self.dest,
            hashlib.sha256(payload).hexdigest(),
        )
        self.assertEqual(seen["range"], "bytes=3-")
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), payload)
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_hash_mismatch_removes_part(self):
        ai_installer.urllib.request.urlopen = lambda req, timeout=90: FakeResponse(
            [b"bad"], headers={"Content-Length": "3"}
        )
        with self.assertRaises(ValueError):
            ai_installer.download_file("http://example.com/m", self.dest, "0" * 64)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_server_without_range_restarts(self):
        with open(self.dest + ".part", "wb") as f:
            f.write(b"xyz")
        ai_installer.urllib.request.urlopen = lambda req, timeout=90: FakeResponse(
            [b"hello"], status=200, headers={"Content-Length": "5"}
        )
        payload = b"hello"
        ai_installer.download_file(
            "http://example.com/m", self.dest, hashlib.sha256(payload).hexdigest()
        )
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), payload)


class InstallAllTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AURORAMATE_AI_DIR")
        os.environ["AURORAMATE_AI_DIR"] = self.tmp.name
        self._old_ready = ai_installer.onnxruntime_ready
        self._old_models = ai_installer.MODELS

    def tearDown(self):
        ai_installer.onnxruntime_ready = self._old_ready
        ai_installer.MODELS = self._old_models
        if self._old_env is None:
            os.environ.pop("AURORAMATE_AI_DIR", None)
        else:
            os.environ["AURORAMATE_AI_DIR"] = self._old_env
        self.tmp.cleanup()

    def test_install_all_success_with_existing_models(self):
        content = b"tiny-model-content"
        digest = hashlib.sha256(content).hexdigest()
        models = os.path.join(self.tmp.name, "models")
        os.makedirs(models)
        with open(os.path.join(models, "tiny.onnx"), "wb") as f:
            f.write(content)
        ai_installer.MODELS = {
            "tiny.onnx": {"sha256": digest, "size_mb": 1, "urls": []},
        }
        ai_installer.onnxruntime_ready = lambda: True
        seen = []
        result = ai_installer.install_all(progress=lambda p, m: seen.append((p, m)))
        self.assertTrue(result)
        self.assertEqual(seen[-1][0], 100)
        self.assertTrue(any("校验" in m for _p, m in seen))

    def test_cancel_before_start_raises_cancelled(self):
        with self.assertRaises(ai_installer.InstallCancelled):
            ai_installer.install_all(should_cancel=lambda: True)


if __name__ == "__main__":
    unittest.main()
