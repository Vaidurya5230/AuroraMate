"""构建产物检查脚本 tools/check_build.py 的测试（不启动真实 exe）。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import check_build, version_sync  # noqa: E402


class CheckBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dist = Path(self.tmp.name) / "AuroraMate"
        internal = self.dist / "_internal"
        resources = internal / "resources"
        resources.mkdir(parents=True)
        self.version = version_sync.read_version()
        (self.dist / "AuroraMate.exe").write_bytes(b"MZ fake exe")
        (internal / "VERSION").write_text(self.version + "\n", encoding="utf-8")
        (resources / "brand.json").write_text(
            json.dumps({"version": self.version}), encoding="utf-8"
        )
        (resources / "splash.png").write_bytes(b"png")
        (resources / "app_icon.png").write_bytes(b"png")
        (resources / "lensfun").mkdir()
        (resources / "lensfun" / "slr-canon.xml").write_text("<lensdatabase/>", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _modules(self):
        return [
            "main", "ai", "ai.inpaint_engine", "ai.upscale_engine",
            "ai.outpaint_engine", "ai.denoise_engine", "ai.env_paths", "PIL",
        ]

    def test_valid_dist_passes(self):
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=self._modules()), \
                mock.patch.object(check_build, "_smoke_launch", return_value=(True, "ok")):
            errors = check_build.check_dist(self.dist)
        self.assertEqual(errors, [])

    def test_missing_version_file_reports(self):
        (self.dist / "_internal" / "VERSION").unlink()
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=self._modules()):
            errors = check_build.check_dist(self.dist, skip_smoke=True)
        self.assertTrue(any("VERSION" in e for e in errors))

    def test_forbidden_modules_detected(self):
        modules = self._modules() + ["torch", "torch.nn", "onnxruntime.capi"]
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=modules):
            errors = check_build.check_dist(self.dist, skip_smoke=True)
        joined = "\n".join(errors)
        self.assertIn("torch", joined)
        self.assertIn("onnxruntime", joined)

    def test_missing_ai_module_detected(self):
        modules = [m for m in self._modules() if m != "ai.denoise_engine"]
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=modules):
            errors = check_build.check_dist(self.dist, skip_smoke=True)
        self.assertTrue(any("ai.denoise_engine" in e for e in errors))

    def test_oversize_dist_detected(self):
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=self._modules()), \
                mock.patch.object(check_build, "_dir_size_mb", return_value=999.0):
            errors = check_build.check_dist(self.dist, skip_smoke=True)
        self.assertTrue(any("超过上限" in e for e in errors))

    def test_missing_exe(self):
        (self.dist / "AuroraMate.exe").unlink()
        errors = check_build.check_dist(self.dist, skip_smoke=True)
        self.assertTrue(errors and "找不到 exe" in errors[0])

    def test_smoke_failure_reported(self):
        with mock.patch.object(check_build, "inspect_pyz_modules", return_value=self._modules()), \
                mock.patch.object(check_build, "_smoke_launch", return_value=(False, "启动冒烟失败")):
            errors = check_build.check_dist(self.dist)
        self.assertIn("启动冒烟失败", "\n".join(errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
