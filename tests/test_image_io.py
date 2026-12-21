"""图像读写与导出回归测试（标准库 unittest，零依赖）。

覆盖 EXIF 读取、长边缩放、JPEG 质量、EXIF 写回。

运行：
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.image_io import fit_long_edge, read_exif, save_image


class FitLongEdgeTest(unittest.TestCase):

    def test_landscape_shrink(self):
        img = Image.new("RGB", (400, 200), (0, 0, 0))
        out = fit_long_edge(img, 200)
        self.assertEqual(out.size, (200, 100))

    def test_portrait_shrink(self):
        img = Image.new("RGB", (200, 400), (0, 0, 0))
        out = fit_long_edge(img, 200)
        self.assertEqual(out.size, (100, 200))

    def test_already_small_is_unchanged(self):
        img = Image.new("RGB", (100, 50), (0, 0, 0))
        out = fit_long_edge(img, 200)
        self.assertIs(out, img, "未超限应原样返回同一对象")

    def test_zero_means_no_shrink(self):
        img = Image.new("RGB", (400, 200), (0, 0, 0))
        self.assertIs(fit_long_edge(img, 0), img)


class SaveImageTest(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="auroramate_save_test_")
        self.img = Image.new("RGB", (60, 40), (120, 60, 30))

    def test_png_roundtrip(self):
        path = os.path.join(self.tmpdir, "a.png")
        save_image(self.img, path)
        with Image.open(path) as out:
            self.assertEqual(out.size, (60, 40))
            self.assertEqual(out.getpixel((0, 0)), (120, 60, 30))

    def test_jpeg_quality_affects_size(self):
        """低质量 JPEG 应比高质量小（用有细节的图测）。"""
        import numpy as np
        arr = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        noisy = Image.fromarray(arr, "RGB")
        low = os.path.join(self.tmpdir, "low.jpg")
        high = os.path.join(self.tmpdir, "high.jpg")
        save_image(noisy, low, quality=30)
        save_image(noisy, high, quality=95)
        self.assertLess(os.path.getsize(low), os.path.getsize(high))

    def test_max_edge_applied_on_save(self):
        path = os.path.join(self.tmpdir, "small.png")
        save_image(self.img, path, max_edge=20)
        with Image.open(path) as out:
            self.assertEqual(out.size, (20, 13))


class ReadExifTest(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="auroramate_exif_test_")

    def test_no_exif_returns_empty(self):
        path = os.path.join(self.tmpdir, "plain.jpg")
        Image.new("RGB", (10, 10), (0, 0, 0)).save(path)
        self.assertEqual(read_exif(path), b"")

    def test_missing_file_returns_empty(self):
        self.assertEqual(read_exif(os.path.join(self.tmpdir, "nope.jpg")), b"")

    def test_reads_written_exif(self):
        """用 PIL 写一段 EXIF，确认能读回。"""
        path = os.path.join(self.tmpdir, "with_exif.jpg")
        exif = Image.Exif()
        exif[0x010F] = "Canon"  # Make
        exif[0x0112] = 6        # Orientation
        Image.new("RGB", (10, 10), (0, 0, 0)).save(path, exif=exif)
        data = read_exif(path)
        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 0)
        # 写回导出图
        out_path = os.path.join(self.tmpdir, "out.jpg")
        save_image(Image.new("RGB", (10, 10), (0, 0, 0)), out_path, exif=data)
        with Image.open(out_path) as out:
            self.assertEqual(out.getexif().get(0x010F), "Canon")


if __name__ == "__main__":
    unittest.main(verbosity=2)
