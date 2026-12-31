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

from engine.image_io import fit_long_edge, load_rgb, read_exif, save_image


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


class OrientationTest(unittest.TestCase):
    """手机竖拍：像素横向存储 + EXIF Orientation=6，打开后应自动摆正。"""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="auroramate_orient_test_")
        self.path = os.path.join(self.tmpdir, "portrait.jpg")
        # 存 40x20 横图：左半红、右半蓝；Orientation=6 表示顺时针旋转 90°
        img = Image.new("RGB", (40, 20), (255, 0, 0))
        for x in range(20, 40):
            for y in range(20):
                img.putpixel((x, y), (0, 0, 255))
        exif = Image.Exif()
        exif[0x0112] = 6
        img.save(self.path, exif=exif)

    def test_load_rgb_applies_orientation(self):
        out = load_rgb(self.path)
        self.assertEqual(out.size, (20, 40))
        # 顺时针 90° 后：原来的左半红变成上半红，右半蓝变成下半蓝
        top = out.getpixel((10, 5))
        bottom = out.getpixel((10, 35))
        self.assertGreater(top[0], 200)       # 上半应为红色（JPEG 有压缩误差）
        self.assertLess(top[2], 60)
        self.assertGreater(bottom[2], 200)    # 下半应为蓝色
        self.assertLess(bottom[0], 60)

    def test_read_exif_resets_orientation_to_normal(self):
        data = read_exif(self.path)
        self.assertTrue(data)
        out_path = os.path.join(self.tmpdir, "out.jpg")
        save_image(load_rgb(self.path), out_path, exif=data)
        with Image.open(out_path) as out:
            self.assertEqual(out.size, (20, 40))
            self.assertEqual(out.getexif().get(0x0112), 1)


class IccColorManagementTest(unittest.TestCase):
    """ICC 色彩管理：非 sRGB 输入转 sRGB，导出嵌入 sRGB 配置。"""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="auroramate_icc_test_")

    def test_srgb_profile_available(self):
        from engine.image_io import srgb_icc_bytes
        icc = srgb_icc_bytes()
        self.assertGreater(len(icc), 100, "应能生成内置 sRGB ICC 配置")
        self.assertEqual(icc, srgb_icc_bytes(), "结果应缓存")

    def test_export_embeds_srgb_icc_profile(self):
        from engine.image_io import srgb_icc_bytes
        for name in ("out.jpg", "out.png"):
            path = os.path.join(self.tmpdir, name)
            save_image(Image.new("RGB", (20, 10), (30, 120, 200)), path)
            with Image.open(path) as out:
                icc = out.info.get("icc_profile")
                self.assertTrue(icc, f"{name} 应嵌入 ICC 配置")
                self.assertEqual(icc, srgb_icc_bytes())

    def test_load_with_srgb_icc_keeps_pixels(self):
        from engine.image_io import srgb_icc_bytes
        path = os.path.join(self.tmpdir, "srgb.png")
        Image.new("RGB", (16, 12), (30, 120, 200)).save(
            path, icc_profile=srgb_icc_bytes()
        )
        out = load_rgb(path)
        self.assertEqual(out.getpixel((4, 4)), (30, 120, 200))

    def test_non_srgb_profile_is_converted(self):
        """模拟嵌入非 sRGB 配置：应走 profileToProfile 路径，而不是直接忽略。"""
        from unittest import mock
        from PIL import ImageCms
        from engine import image_io
        icc = image_io.srgb_icc_bytes()
        self.assertTrue(icc)
        path = os.path.join(self.tmpdir, "tagged.png")
        Image.new("RGB", (16, 12), (30, 120, 200)).save(path, icc_profile=icc)
        calls = []

        def fake_convert(image, profile_bytes):
            calls.append(len(profile_bytes))
            return image

        with mock.patch.object(image_io, "_icc_is_srgb", return_value=False), \
                mock.patch.object(image_io, "_convert_to_srgb", side_effect=fake_convert):
            # 重建带 ICC 的文件后加载，确认非 sRGB 会触发转换
            Image.new("RGB", (16, 12), (30, 120, 200)).save(path, icc_profile=icc)
            out = image_io.load_rgb(path)
            self.assertEqual(calls, [len(icc)], "非 sRGB 配置应触发色彩转换")
            self.assertEqual(out.getpixel((1, 1)), (30, 120, 200))
            # 直接验证转换函数本身不抛异常且输出 RGB
            src = Image.new("RGB", (8, 8), (10, 20, 30))
            dst = image_io._convert_to_srgb(src, icc)
            self.assertEqual(dst.mode, "RGB")

    def test_corrupt_icc_falls_back_to_plain_rgb(self):
        from engine.image_io import load_rgb
        # 直接调用内部函数验证坏配置不会抛异常
        from engine.image_io import _convert_to_srgb
        img = Image.new("RGB", (8, 8), (11, 22, 33))
        out = _convert_to_srgb(img, b"not-an-icc-profile")
        self.assertEqual(out.getpixel((0, 0)), (11, 22, 33))


class BitDepth16Test(unittest.TestCase):
    """16-bit PNG / TIFF 导出：检查文件头位深、像素值与 ICC 保留。"""

    def setUp(self):
        import numpy as np
        from PIL import Image as PILImage
        self.tmpdir = tempfile.mkdtemp(prefix="auroramate_16bit_test_")
        arr = np.zeros((4, 3, 3), dtype=np.uint8)
        arr[..., 0] = 10
        arr[..., 1] = 128
        arr[..., 2] = 255
        arr[1, 1] = (1, 2, 3)
        self.img = PILImage.fromarray(arr, "RGB")

    def _read_png16_pixels(self, path):
        import struct
        import zlib
        with open(path, "rb") as fh:
            data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        pos = 8
        idat = b""
        header = None
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            kind = data[pos + 4:pos + 8]
            body = data[pos + 8:pos + 8 + length]
            if kind == b"IHDR":
                header = struct.unpack(">IIBBBBB", body)
            elif kind == b"IDAT":
                idat += body
            pos += 12 + length
        self.assertEqual(header[2], 16, "PNG 位深应为 16")
        self.assertEqual(header[3], 2, "PNG 颜色类型应为 RGB(2)")
        raw = zlib.decompress(idat)
        w, h = header[0], header[1]
        stride = 1 + w * 3 * 2
        rows = []
        for y in range(h):
            row = raw[y * stride + 1:(y + 1) * stride]
            rows.append([struct.unpack(">HHH", row[x * 6:(x + 1) * 6]) for x in range(w)])
        return rows

    def test_png16_header_and_values(self):
        path = os.path.join(self.tmpdir, "deep.png")
        save_image(self.img, path, bits=16)
        rows = self._read_png16_pixels(path)
        self.assertEqual(rows[0][0], (10 * 257, 128 * 257, 255 * 257))
        self.assertEqual(rows[1][1], (1 * 257, 2 * 257, 3 * 257))
        with Image.open(path) as out:
            self.assertEqual(out.size, (3, 4))
            self.assertEqual(out.getpixel((0, 0)), (10, 128, 255))

    def test_tiff16_bits_and_icc(self):
        path = os.path.join(self.tmpdir, "deep.tif")
        save_image(self.img, path, bits=16)
        with Image.open(path) as out:
            self.assertEqual(out.size, (3, 4))
            self.assertEqual(tuple(out.tag_v2.get(258)), (16, 16, 16))
            self.assertEqual(out.tag_v2.get(277), 3)
            self.assertIn(34675, out.tag_v2, "TIFF 应包含 ICCProfile 标签")
            self.assertEqual(out.getpixel((0, 0)), (10, 128, 255))

    def test_16bit_ignored_for_jpeg(self):
        path = os.path.join(self.tmpdir, "plain.jpg")
        save_image(self.img, path, bits=16)
        with Image.open(path) as out:
            self.assertEqual(out.format, "JPEG")
            self.assertEqual(out.size, (3, 4))

    def test_16bit_png_respects_max_edge(self):
        path = os.path.join(self.tmpdir, "small16.png")
        save_image(self.img, path, max_edge=2, bits=16)
        with Image.open(path) as out:
            self.assertEqual(out.size, (2, 2))


class RawOptionTest(unittest.TestCase):
    def test_preset_keeps_demosaic_choice(self):
        from engine.presets import make_preset, normalize_payload
        from engine.raw import RawParams
        p = make_preset("RAW", [0] * 5, [0] * 3, [0] * 5,
                        raw=RawParams(demosaic="dcb"))
        self.assertEqual(p["raw"]["demosaic"], "dcb")
        self.assertEqual(normalize_payload(p)["raw"]["demosaic"], "dcb")
        bad = normalize_payload({"raw": {"demosaic": "nope"}})
        self.assertEqual(bad["raw"]["demosaic"], "ahd")
        old = normalize_payload({"raw": {"exposure": 0.5}})
        self.assertEqual(old["raw"]["demosaic"], "ahd")


if __name__ == "__main__":
    unittest.main(verbosity=2)
