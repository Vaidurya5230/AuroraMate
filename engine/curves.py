"""曲线调色（engine 层）：RGB 主曲线 + 红/绿/蓝单通道曲线。

控制点是 (x, y) 列表，坐标都在 0~1，端点固定 (0,0)/(1,1)。
先查表生成 256 级 LUT，再用 NumPy 一次性映射，预览和全分辨率都很快。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .extra import normalize_curves
from .image_io import to_bytes

SIZE = 256


def curve_lut(points, size: int = SIZE) -> np.ndarray:
    """把控制点插值成 0~255 的查找表。恒等曲线返回 None。"""
    pts = normalize_curves({"master": points}) or {}
    if "master" not in pts:
        return None
    xs = np.array([p[0] for p in pts["master"]], dtype=np.float32) * (size - 1)
    ys = np.array([p[1] for p in pts["master"]], dtype=np.float32) * (size - 1)
    lut = np.interp(np.arange(size, dtype=np.float32), xs, ys)
    return lut.astype(np.float32)


def apply_curves(image: Image.Image, curves=None) -> Image.Image:
    """应用曲线；curves 为 {master/red/green/blue: [[x,y], ...]} 或 None。"""
    spec = normalize_curves(curves)
    if spec is None:
        return image.copy()
    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).reshape(h, w, 3).copy()
    master = curve_lut(spec.get("master"))
    if master is not None:
        arr = master[arr].astype(np.uint8)
    for channel, key in enumerate(("red", "green", "blue")):
        if key in spec:
            lut = curve_lut(spec[key])
            if lut is not None:
                arr[:, :, channel] = lut[arr[:, :, channel]].astype(np.uint8)
    return Image.frombytes("RGB", image.size, arr.tobytes())
