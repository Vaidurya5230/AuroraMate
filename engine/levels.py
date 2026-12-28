"""色阶（engine 层）：输入黑/白场、伽马、输出黑/白场。

参数顺序与 engine.extra.DEFAULT_LEVELS 一致：
[输入黑场(0~240), 输入白场(15~255), 伽马UI(100=1.0), 输出黑场, 输出白场]
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .extra import normalize_levels
from .image_io import to_bytes

SIZE = 256


def levels_lut(values) -> np.ndarray | None:
    """把色阶参数转成 256 级查找表；默认参数返回 None。"""
    spec = normalize_levels(values)
    if spec is None:
        return None
    in_black, in_white, gamma_ui, out_black, out_white = [float(v) for v in spec]
    gamma = gamma_ui / 100.0
    x = np.arange(SIZE, dtype=np.float32)
    t = np.clip((x - in_black) / max(1.0, in_white - in_black), 0.0, 1.0)
    t = np.power(t, 1.0 / max(0.05, gamma))
    return np.clip(out_black + t * (out_white - out_black), 0.0, 255.0).astype(np.float32)


def apply_levels(image: Image.Image, values=None) -> Image.Image:
    """应用色阶；values 为 5 个整数或 None（不改变图像）。"""
    lut = levels_lut(values)
    if lut is None:
        return image.copy()
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).copy()
    mapped = lut[arr].astype(np.uint8)
    return Image.frombytes("RGB", image.size, mapped.tobytes())
