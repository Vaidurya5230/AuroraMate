"""色阶 + 曲线合并查找表（engine 层）。

色阶和曲线都是逐通道的整数映射（输入 0~255 → 输出 0~255），
在渲染管线里原先要分别做 levels、主曲线、R/G/B 单通道曲线共 5 次全图查表。
这里把整条链路合成 3 张 256 级 uint8 表（R/G/B 各一张），全图只查 1 次。

合并时严格按原顺序做整数台阶截断（与逐层 apply_levels / apply_curves
中的 astype(np.uint8) 一致），因此结果与逐层应用逐像素完全相同。
构建结果用 LRU 缓存，拖动滑块时同一组参数只算一次。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .curves import curve_lut
from .extra import normalize_curves, normalize_levels
from .levels import levels_lut

SIZE = 256
_IDENTITY = np.arange(SIZE, dtype=np.uint8)


def _to_u8_lut(table) -> np.ndarray:
    """把 0~255 的浮点查找表截断成 uint8（与原逐层实现的 astype(np.uint8) 相同）。"""
    return np.clip(table, 0, 255).astype(np.uint8)


@lru_cache(maxsize=64)
def _build_cached(levels_key, curves_key) -> np.ndarray:
    levels = list(levels_key) if levels_key is not None else None
    curves = {}
    if curves_key is not None:
        for ch, points in curves_key:
            curves[ch] = [list(p) for p in points]

    base = _IDENTITY
    if levels is not None:
        lv = levels_lut(levels)
        if lv is not None:
            base = _to_u8_lut(lv)[base]

    master = None
    if "master" in curves:
        ml = curve_lut(curves["master"])
        if ml is not None:
            master = _to_u8_lut(ml)

    channel_tables = []
    for key in ("red", "green", "blue"):
        mapped = master[base] if master is not None else base
        if key in curves:
            cl = curve_lut(curves[key])
            if cl is not None:
                mapped = _to_u8_lut(cl)[mapped]
        channel_tables.append(mapped)
    lut = np.stack(channel_tables).astype(np.uint8)
    lut.setflags(write=False)
    return lut


def combined_tone_lut(levels=None, curves=None) -> np.ndarray | None:
    """把色阶与曲线合并成形状 (3, 256) 的 uint8 查找表；都是默认值返回 None。"""
    lv = normalize_levels(levels)
    cv = normalize_curves(curves)
    if lv is None and cv is None:
        return None
    levels_key = tuple(lv) if lv is not None else None
    curves_key = tuple(
        (ch, tuple((float(p[0]), float(p[1])) for p in pts))
        for ch, pts in cv.items()
    ) if cv is not None else None
    return _build_cached(levels_key, curves_key)


def apply_tone_lut(image, lut: np.ndarray):
    """把 (3, 256) 合并查找表一次性应用到 PIL RGB 图像，返回新图像。"""
    from PIL import Image

    w, h = image.size
    arr = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(h, w, 3)
    out = np.empty_like(arr)
    for channel in range(3):
        out[:, :, channel] = lut[channel][arr[:, :, channel]]
    return Image.frombytes("RGB", image.size, out.tobytes())
