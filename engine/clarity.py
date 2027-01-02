"""清晰度（engine 层）：基于亮度中频带通的局部对比度增强。

只增强亮度（不放大色差），避免彩色边缘的噪点和色晕；
strength = 0 时原样返回，100 为较强但仍可控的效果。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from .image_io import to_bytes

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def apply_clarity(image: Image.Image, strength: int = 0, max_edge=None) -> Image.Image:
    """增强中频细节与局部对比度，strength 范围 0~100。

    max_edge: 局部渲染（ROI）时传入整张图的长边，保证模糊半径与整图渲染一致。
    """
    amount = max(0, min(100, int(strength)))
    if amount == 0:
        return image.copy()
    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)
    luma = arr @ LUMA
    # 中频 = 原亮度 - 高斯模糊亮度，半径随图像尺寸略微缩放
    basis = max(w, h) if max_edge is None else max(int(max_edge), 1)
    radius = max(2.0, min(12.0, basis / 160.0))
    blurred = np.asarray(
        Image.fromarray(luma.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius)),
        dtype=np.float32,
    )
    detail = luma - blurred
    factor = (amount / 100.0) * 1.6
    out = arr + (detail * factor)[:, :, None]
    clipped = np.clip(out, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", (w, h), clipped.tobytes())
