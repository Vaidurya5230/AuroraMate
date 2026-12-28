"""去雾（engine 层）：暗通道先验（Dark Channel Prior）的轻量实现。

为保持预览流畅，暗通道和透射率在缩小图上计算再双线性放回原尺寸；
strength 控制去雾强度，0 时原样返回，并按强度与原图混合防止过曝。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .image_io import to_bytes

MAX_SIDE = 420   # 暗通道计算的最大边长
RADIUS = 5       # 局部最小值窗口半径（在缩小图上）


def _min_filter(arr: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """二维局部最小值滤波，等价于 (2r+1)×(2r+1) 的 erode。"""
    padded = np.pad(arr, radius, mode="edge")
    h, w = arr.shape
    slices = [padded[dy:dy + h, dx:dx + w]
              for dy in range(2 * radius + 1) for dx in range(2 * radius + 1)]
    return np.minimum.reduce(slices)


def apply_dehaze(image: Image.Image, strength: int = 0) -> Image.Image:
    """去除雾气/ hazy 感；strength 范围 0~100。"""
    amount = max(0, min(100, int(strength)))
    if amount == 0:
        return image.copy()
    w, h = image.size
    original = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)

    scale = min(1.0, MAX_SIDE / max(w, h))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = np.asarray(
        image.resize((sw, sh), Image.BILINEAR), dtype=np.float32
    )
    dark = _min_filter(np.min(small, axis=2) / 255.0)

    # 大气光：暗通道最亮的前 0.1% 像素在原图中的平均颜色
    flat_idx = np.argsort(dark.ravel())[-max(1, dark.size // 1000):]
    sy, sx = np.unravel_index(flat_idx, dark.shape)
    air_light = np.mean(small[sy, sx], axis=0)
    air_light = np.clip(air_light, 110.0, 255.0)

    omega = 0.75 * (amount / 100.0)
    transmission = np.clip(1.0 - omega * dark, 0.15, 1.0)
    transmission_img = Image.fromarray(
        (transmission * 255).astype(np.uint8), "L"
    ).filter(ImageFilter.GaussianBlur(2.0))
    if (sw, sh) != (w, h):
        transmission_img = transmission_img.resize((w, h), Image.BILINEAR)
    t = np.asarray(transmission_img, dtype=np.float32)[:, :, None] / 255.0
    t = np.maximum(t, 0.15)

    restored = (original - air_light[None, None, :]) / t + air_light[None, None, :]
    blend = (amount / 100.0) * 0.9
    out = original * (1.0 - blend) + restored * blend
    return Image.frombytes("RGB", (w, h), np.clip(out, 0, 255).astype(np.uint8).tobytes())
