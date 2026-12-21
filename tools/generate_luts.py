"""程序化生成 AuroraMate 自带的风格化 3D LUT。

运行（在项目根目录）：
    .venv/Scripts/python.exe tools/generate_luts.py

生成的 .cube 完全由下面的公式决定，不依赖外部素材，也没有授权问题。
写出时严格遵守 .cube 规范：红通道变化最快、蓝通道变化最慢。
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "resources", "luts")
SIZE = 33


def _grid():
    axis = np.linspace(0.0, 1.0, SIZE, dtype=np.float32)
    return np.meshgrid(axis, axis, axis, indexing="ij")


def _luma(r, g, b):
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _desaturate(r, g, b, amount):
    y = _luma(r, g, b)
    return (r + (y - r) * amount, g + (y - g) * amount, b + (y - b) * amount)


def cool_cinema(r, g, b):
    """冷青电影：压红提蓝，轻微加对比。"""
    y = _luma(r, g, b)
    return (
        np.clip(0.50 + (r - 0.5) * 1.10, 0, 1) * (0.94 + 0.06 * (1 - y)),
        np.clip(0.50 + (g - 0.5) * 1.08, 0, 1) * 1.01,
        np.clip(0.50 + (b - 0.5) * 1.14, 0, 1) * 1.06,
    )


def teal_orange(r, g, b):
    """青橙：暗部偏青、亮部偏橙。"""
    y = _luma(r, g, b)
    shadow = np.clip(1.0 - y * 1.6, 0, 1)
    highlight = np.clip((y - 0.45) * 2.0, 0, 1)
    return (
        r + 0.10 * highlight - 0.04 * shadow,
        g + 0.03 * shadow,
        b + 0.13 * shadow - 0.05 * highlight,
    )


def faded_film(r, g, b):
    """褪色胶片：抬起黑场、压低白场，微微偏暖。"""
    return (0.07 + r * 0.88 + 0.02, 0.07 + g * 0.88 + 0.01, 0.07 + b * 0.88)


def bw_high_contrast(r, g, b):
    """黑白高对比：轻微冷调的单色。"""
    y = np.clip((_luma(r, g, b) - 0.5) * 1.35 + 0.5, 0, 1)
    return y * 1.01, y, y * 0.98


def tungsten_warm(r, g, b):
    """暖黄钨丝：加强红黄、压低蓝。"""
    return r * 1.06 + 0.02, g * 1.00, b * 0.84


def soft_matte(r, g, b):
    """柔焦低对比：整体轻微提亮的低反差。"""
    return 0.10 + r * 0.82, 0.10 + g * 0.82, 0.10 + b * 0.82


def linen_retro(r, g, b):
    """亚麻复古：淡黄绿、低饱和、褪色。"""
    rr, gg, bb = 0.05 + r * 0.90 + 0.03, 0.05 + g * 0.90 + 0.02, 0.04 + b * 0.84
    return _desaturate(rr, gg, bb, 0.12)


def blue_night(r, g, b):
    """蓝调夜景：暗部推蓝青，压低红。"""
    y = _luma(r, g, b)
    shadow = np.clip(1.0 - y * 1.5, 0, 1)
    return (
        r * 0.82 - 0.02 * shadow,
        g * 0.94 + 0.04 * shadow,
        b * 1.12 + 0.05 * shadow,
    )


STYLES = (
    ("06_CoolCinema_冷青电影", cool_cinema),
    ("07_TealOrange_青橙", teal_orange),
    ("08_FadedFilm_褪色胶片", faded_film),
    ("09_BW_HighContrast_黑白高对比", bw_high_contrast),
    ("10_TungstenWarm_暖黄钨丝", tungsten_warm),
    ("11_SoftMatte_柔焦低对比", soft_matte),
    ("12_LinenRetro_亚麻复古", linen_retro),
    ("13_BlueNight_蓝调夜景", blue_night),
)


def write_cube(name, transform, directory=OUT_DIR):
    r, g, b = _grid()
    out = np.clip(np.stack(transform(r, g, b), axis=-1), 0.0, 1.0)
    # 内部是 [红, 绿, 蓝] 轴；写出时蓝最外层、红最内层
    data = out.transpose(2, 1, 0, 3).reshape(-1, 3)
    lines = [f"TITLE {name}", f"LUT_3D_SIZE {SIZE}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines.extend(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in data)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ".cube")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main():
    from engine.lut import load_cube, validate_lut

    for name, transform in STYLES:
        path = write_cube(name, transform)
        ok, reasons = validate_lut(load_cube(path))
        status = "通过" if ok else "未通过：" + "；".join(reasons)
        print(f"{name}: {status}")


if __name__ == "__main__":
    main()
