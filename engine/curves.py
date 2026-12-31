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


def _pchip_eval(x, y, xq):
    """单调三次 Hermite 插值（Fritsch–Carlson / PCHIP）。

    与分段线性相比曲线过渡更平滑，同时严格保持单调性：
    控制点之间的局部极值处斜率置 0，不会出现普通三次样条的过冲震荡。
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    n = len(x)
    if n == 2:
        return np.interp(xq, x, y)
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros(n, dtype=np.float64)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    def endpoint(h0, h1, d0, d1):
        m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(m) != np.sign(d0):
            m = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(m) > 3.0 * abs(d0):
            m = 3.0 * d0
        return m

    d[0] = endpoint(h[0], h[1], delta[0], delta[1])
    d[-1] = endpoint(h[-1], h[-2], delta[-1], delta[-2])

    idx = np.searchsorted(x, xq, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    hk = x[idx + 1] - x[idx]
    t = (xq - x[idx]) / hk
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return (h00 * y[idx] + h10 * hk * d[idx]
            + h01 * y[idx + 1] + h11 * hk * d[idx + 1])


def curve_lut(points, size: int = SIZE) -> np.ndarray:
    """把控制点插值成 0~255 的查找表（单调三次样条）；恒等曲线返回 None。"""
    pts = normalize_curves({"master": points}) or {}
    if "master" not in pts:
        return None
    xs = np.array([p[0] for p in pts["master"]], dtype=np.float64) * (size - 1)
    ys = np.array([p[1] for p in pts["master"]], dtype=np.float64) * (size - 1)
    grid = np.arange(size, dtype=np.float64)
    lut = _pchip_eval(xs, ys, grid)
    return np.clip(lut, 0.0, 255.0).astype(np.float32)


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
