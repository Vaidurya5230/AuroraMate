"""发布脚本 tools/release.py 的辅助函数与流程测试（全部本地，不联网）。"""

import io
import os
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools import release, version_sync  # noqa: E402


class ReleaseHelperTest(unittest.TestCase):
    def test_version_tag(self):
        self.assertEqual(release.version_tag("0.7"), "07")
        self.assertEqual(release.version_tag("0.6.1"), "061")

    def test_checksum_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a = tmp / "a.bin"
            a.write_bytes(b"hello")
            b = tmp / "b.bin"
            b.write_bytes(b"world")
            entries = release.write_checksums([a, b], tmp / "SHA256SUMS.txt")
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0][1], release.sha256_file(a))
            text = (tmp / "SHA256SUMS.txt").read_text(encoding="utf-8")
            self.assertIn(f"{release.sha256_file(a)}  a.bin", text)
            self.assertEqual(len(release.sha256_file(a)), 64)

    def _make_fake_dist(self, tmp):
        dist = Path(tmp) / "dist" / "AuroraMate"
        (dist / "_internal" / "resources").mkdir(parents=True)
        (dist / "AuroraMate.exe").write_bytes(b"MZ fake")
        for name in ("splash.png", "app_icon.png", "brand.json"):
            (dist / "_internal" / "resources" / name).write_bytes(b"x")
        lensfun = dist / "_internal" / "resources" / "lensfun"
        lensfun.mkdir()
        (lensfun / "slr-canon.xml").write_bytes(b"<lensdatabase/>")
        return dist

    def test_make_portable_zip_missing_lensfun(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            dist = self._make_fake_dist(tmp)
            shutil.rmtree(dist / "_internal" / "resources" / "lensfun")
            with self.assertRaises(FileNotFoundError):
                release.make_portable_zip(dist, Path(tmp) / "x.zip")

    def test_make_portable_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            dist = self._make_fake_dist(tmp)
            out = Path(tmp) / "portable.zip"
            release.make_portable_zip(dist, out)
            with zipfile.ZipFile(out) as zf:
                names = set(zf.namelist())
            self.assertIn("AuroraMate/AuroraMate.exe", names)
            self.assertIn("AuroraMate/_internal/resources/brand.json", names)

    def test_make_portable_zip_missing_resource(self):
        with tempfile.TemporaryDirectory() as tmp:
            dist = self._make_fake_dist(tmp)
            (dist / "_internal" / "resources" / "splash.png").unlink()
            with self.assertRaises(FileNotFoundError):
                release.make_portable_zip(dist, Path(tmp) / "x.zip")

    def test_dry_run_does_not_modify_version(self):
        before = version_sync.read_version()
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = release.main(["--dry-run", "--version", "9.9"])
        self.assertEqual(code, 0)
        self.assertIn("9.9", buf.getvalue())
        self.assertIn("未启用", buf.getvalue())
        self.assertEqual(version_sync.read_version(), before)


class GithubReleaseApiTest(unittest.TestCase):
    def test_create_release_new(self):
        calls = []

        def fake(method, url, token, data=None, content_type="application/json"):
            calls.append((method, url))
            if method == "GET":
                return 404, {"message": "Not Found"}
            return 201, {"id": 1, "upload_url": "https://upload.example/u/{?name}"}

        with mock.patch.object(release, "_github_request", side_effect=fake):
            result = release.create_or_get_release("o/r", "v1.0", "T", "B", "tok")
        self.assertEqual(result["id"], 1)
        self.assertEqual([c[0] for c in calls], ["GET", "POST"])

    def test_create_release_existing_patches(self):
        calls = []

        def fake(method, url, token, data=None, content_type="application/json"):
            calls.append(method)
            if method == "GET":
                return 200, {"id": 5, "upload_url": "u"}
            return 200, {"id": 5, "upload_url": "u"}

        with mock.patch.object(release, "_github_request", side_effect=fake):
            result = release.create_or_get_release("o/r", "v1.0", "T", "B", "tok")
        self.assertEqual(result["id"], 5)
        self.assertEqual(calls, ["GET", "PATCH"])

    def test_upload_asset_deletes_existing_same_name(self):
        calls = []

        def fake(method, url, token, data=None, content_type="application/json"):
            calls.append((method, url))
            if method == "GET":
                return 200, [{"name": "a.zip", "url": "https://api.example/assets/9"}]
            if method == "DELETE":
                return 204, None
            return 201, {"browser_download_url": "https://dl/a.zip"}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.zip"
            path.write_bytes(b"zipdata")
            with mock.patch.object(release, "_github_request", side_effect=fake):
                asset = release.upload_release_asset(
                    {"upload_url": "https://upload.example/u/{?name}",
                     "url": "https://api.example/releases/1"},
                    "tok", path,
                )
        self.assertEqual(asset["browser_download_url"], "https://dl/a.zip")
        methods = [c[0] for c in calls]
        self.assertEqual(methods, ["GET", "DELETE", "POST"])
        self.assertIn("name=a.zip", calls[-1][1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
