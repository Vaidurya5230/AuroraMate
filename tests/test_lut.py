"""LUT 引擎回归测试（标准库 unittest，无需额外依赖）。

核心回归点：.cube 规范按「红变化最快」存储，加载时必须转成
内部 [红, 绿, 蓝] 轴顺序，否则红蓝会被交换（纯红→纯蓝）。

运行：
    .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

# 让测试从项目根目录导入 engine
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from engine.lut import LUT, load_cube, validate_lut


def write_identity_cube(path, size=2):
    """按 .cube 规范写一个恒等 3D LUT：红变化最快、蓝变化最慢。"""
    lines = ["TITLE Identity", f"LUT_3D_SIZE {size}"]
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(
                    f"{r / (size - 1):.6f} {g / (size - 1):.6f} {b / (size - 1):.6f}"
                )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


_TMPDIR = tempfile.mkdtemp(prefix="auroramate_lut_test_")
_IDENTITY_PATH = os.path.join(_TMPDIR, "identity.cube")
write_identity_cube(_IDENTITY_PATH, size=2)


class IdentityLUTTest(unittest.TestCase):
    """恒等 LUT：输出必须等于输入，这是捕获轴顺序错误的关键测试。"""

    @classmethod
    def setUpClass(cls):
        cls.lut = load_cube(_IDENTITY_PATH)

    def test_primary_colors_not_swapped(self):
        """纯红不能变纯蓝，纯蓝不能变纯红（曾经的 bug）。"""
        cases = {
            "红": ([1, 0, 0], [1, 0, 0]),
            "绿": ([0, 1, 0], [0, 1, 0]),
            "蓝": ([0, 0, 1], [0, 0, 1]),
            "黄": ([1, 1, 0], [1, 1, 0]),
            "青": ([0, 1, 1], [0, 1, 1]),
            "品红": ([1, 0, 1], [1, 0, 1]),
            "灰": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        }
        for label, (src, expect) in cases.items():
            with self.subTest(color=label):
                rgb = np.array([src], dtype=np.float32)
                out = self.lut.apply(rgb, 1.0)[0]
                np.testing.assert_allclose(
                    out, expect, atol=1e-6,
                    err_msg=f"恒等 LUT 下 {label} 被改变",
                )

    def test_identity_across_full_rgb_grid(self):
        """8 级 RGB 网格全部采样，三通道逐一核对。"""
        level = np.linspace(0, 1, 8, dtype=np.float32)
        grid = np.array(
            [[r, g, b] for r in level for g in level for b in level],
            dtype=np.float32,
        )
        np.testing.assert_allclose(self.lut.apply(grid, 1.0), grid, atol=1e-6)

    def test_corners_map_to_corners(self):
        """size=2 的恒等 LUT，八个角点精确落在对应输入。"""
        corners = np.array(
            [[r, g, b] for r in (0, 1) for g in (0, 1) for b in (0, 1)],
            dtype=np.float32,
        )
        np.testing.assert_allclose(self.lut.apply(corners, 1.0), corners, atol=1e-6)

    def test_strength_blend(self):
        """恒等 LUT 与任意强度混合都应等于原图。"""
        rgb = np.array([[0.2, 0.6, 0.9]], dtype=np.float32)
        for strength in (0.0, 0.25, 0.5, 1.0):
            with self.subTest(strength=strength):
                np.testing.assert_allclose(
                    self.lut.apply(rgb, strength), rgb, atol=1e-6
                )


class InterpPropertyTest(unittest.TestCase):
    """三线性插值的通用性质。"""

    def test_out_of_range_is_clipped(self):
        lut = LUT(np.zeros((2, 2, 2, 3), dtype=np.float32))
        rgb = np.array([[-0.5, 0.5, 1.5]], dtype=np.float32)
        out = lut.apply(rgb, 1.0)
        self.assertGreaterEqual(out.min(), 0.0)
        self.assertLessEqual(out.max(), 1.0)

    def test_3x3_interpolation_is_smooth(self):
        """size=3 恒等 LUT 的中间值应线性插值，不应跳变。"""
        path = os.path.join(_TMPDIR, "identity3.cube")
        write_identity_cube(path, size=3)
        lut = load_cube(path)
        rgb = np.array([[0.25, 0.75, 0.5]], dtype=np.float32)
        np.testing.assert_allclose(lut.apply(rgb, 1.0), rgb, atol=1e-6)


class RealPresetTest(unittest.TestCase):
    """用真实预设验证色彩方向（不是绝对数值）。"""

    @classmethod
    def setUpClass(cls):
        cls.luts_dir = os.path.join(ROOT, "resources", "luts")

    def test_portra400_red_stays_warm(self):
        """Portra 400 下纯红应仍是暖红，不能变青蓝。"""
        path = os.path.join(self.luts_dir, "01_Portra400_人像.cube")
        if not os.path.exists(path):
            self.skipTest("未找到内置预设")
        lut = load_cube(path)
        out = lut.apply(np.array([[1, 0, 0]], dtype=np.float32), 1.0)[0]
        r, g, b = out
        self.assertGreater(r, b, f"纯红被映射成偏蓝：{out}")
        self.assertGreater(r, g, f"纯红被映射成偏绿：{out}")


class LUTValidationTest(unittest.TestCase):
    """加载闸门：必须能抓出红蓝轴颠倒的坏 LUT。"""

    def test_identity_lut_passes(self):
        ok, reasons = validate_lut(load_cube(_IDENTITY_PATH))
        self.assertTrue(ok, reasons)

    def test_swapped_axis_lut_is_rejected(self):
        """把恒等表的红蓝轴对调，自检必须报错。"""
        lut = load_cube(_IDENTITY_PATH)
        swapped = LUT(lut.table.transpose(2, 1, 0, 3))
        ok, reasons = validate_lut(swapped)
        self.assertFalse(ok)
        self.assertTrue(any("红蓝轴" in reason for reason in reasons))

    def test_new_builtin_luts_all_pass(self):
        """程序化生成的第二批 LUT 必须全部通过自检。"""
        luts_dir = os.path.join(ROOT, "resources", "luts")
        for filename in sorted(os.listdir(luts_dir)):
            if not filename[:2].isdigit() or int(filename[:2]) < 6:
                continue
            if not filename.endswith(".cube"):
                continue
            ok, reasons = validate_lut(load_cube(os.path.join(luts_dir, filename)))
            self.assertTrue(ok, f"{filename}: {reasons}")

    def test_formerly_swapped_luts_are_fixed(self):
        """03/04/05 曾因红蓝轴颠倒被标记，修复后必须持续通过自检。"""
        luts_dir = os.path.join(ROOT, "resources", "luts")
        for idx in (3, 4, 5):
            matches = [n for n in os.listdir(luts_dir) if n.startswith(str(idx).zfill(2))]
            if not matches:
                continue
            ok, reasons = validate_lut(load_cube(os.path.join(luts_dir, matches[0])))
            self.assertTrue(ok, f"{matches[0]}: {reasons}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
