"""版本号统一（VERSION 单一来源与同步工具）测试。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import version_sync  # noqa: E402


class VersionUnifyTest(unittest.TestCase):
    def test_repo_versions_consistent(self):
        version = version_sync.read_version()
        self.assertTrue(version_sync.is_valid_version(version))
        self.assertEqual(version_sync.find_issues(), [])
        from app.version import app_version
        self.assertEqual(app_version(), version)
        with open(os.path.join(ROOT, "resources", "brand.json"), encoding="utf-8") as f:
            brand = json.load(f)
        self.assertEqual(brand["version"], version)
        self.assertEqual(brand["version_text"], f"v {version}  ·  正在启动...")

    def test_setup_app_reads_version_file(self):
        self.assertEqual(version_sync.setup_app_version(), version_sync.read_version())

    def test_render_iss_replaces_tokens(self):
        content = version_sync.render_iss("9.8", "..\\dist_v98\\AuroraMate")
        self.assertNotIn("@VERSION@", content)
        self.assertNotIn("@SOURCE_DIR@", content)
        self.assertIn('#define MyAppVersion "9.8"', content)
        self.assertIn('OutputBaseFilename=AuroraMate_v9.8_Setup', content)
        self.assertIn('#define SourceDir "..\\dist_v98\\AuroraMate"', content)
        self.assertIn("PrivilegesRequiredOverridesAllowed=dialog", content)

    def test_bump_and_sync_on_temp_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("0.6\n", encoding="utf-8")
            (root / "resources").mkdir()
            (root / "resources" / "brand.json").write_text(
                json.dumps({"app_name": "AuroraMate", "version": "0.6",
                            "version_text": "v 0.6  ·  正在启动..."}, ensure_ascii=False),
                encoding="utf-8",
            )
            (root / "installer").mkdir()
            (root / "installer" / "setup_app.py").write_text(
                "def _read():\n    pass\nVERSION = 'x'\n", encoding="utf-8"
            )
            (root / "README.md").write_text(
                "下载 `AuroraMate_v0.6_Setup.exe` 或 `AuroraMate_v0.6_Windows.zip`。",
                encoding="utf-8",
            )
            new_version = version_sync.bump_version(root=root)
            self.assertEqual(new_version, "0.7")
            self.assertEqual(version_sync.read_version(root), "0.7")
            brand = json.loads((root / "resources" / "brand.json").read_text(encoding="utf-8"))
            self.assertEqual(brand["version"], "0.7")
            self.assertEqual(brand["version_text"], "v 0.7  ·  正在启动...")
            readme = (root / "README.md").read_text(encoding="utf-8")
            self.assertIn("AuroraMate_v0.7_Setup.exe", readme)
            self.assertIn("AuroraMate_v0.7_Windows.zip", readme)
            self.assertNotIn("v0.6_", readme)

    def test_patch_bump_and_invalid_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version_sync.write_version("1.2.3", root)
            self.assertEqual(version_sync.bump_version(root, part="patch"), "1.2.4")
            self.assertEqual(version_sync.bump_version(root, part="patch"), "1.2.5")
            with self.assertRaises(ValueError):
                version_sync.write_version("v1.x", root)
            self.assertFalse(version_sync.is_valid_version("abc"))

    def test_find_issues_reports_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version_sync.write_version("0.9", root)
            (root / "resources" / "brand.json").write_text(
                json.dumps({"version": "0.1", "version_text": "v 0.1"}), encoding="utf-8"
            )
            (root / "installer").mkdir()
            (root / "installer" / "setup_app.py").write_text(
                "APP_VERSION = '0.1'\n", encoding="utf-8"
            )
            (root / "README.md").write_text(
                "下载 `AuroraMate_v0.1_Setup.exe`。", encoding="utf-8"
            )
            issues = version_sync.find_issues(root)
            self.assertEqual(len(issues), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
