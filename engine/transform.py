"""几何变换（engine 层）：旋转 90° 倍数与水平翻转，图像和蒙版同步处理。

返回新图，不修改传入对象；旋转角度自动归一到 0/90/180/270。
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def normalize_rotation(degrees) -> int:
    try:
        value = int(round(float(degrees)))
    except (TypeError, ValueError):
        return 0
    return value % 360


def rotate_image(image: Image.Image, degrees: int = 0) -> Image.Image:
    """按 90° 倍数顺时针旋转（PIL ROTATE_90 为逆时针，故取反）。"""
    angle = normalize_rotation(degrees)
    if angle == 0:
        return image.copy()
    table = {90: Image.Transpose.ROTATE_270,
             180: Image.Transpose.ROTATE_180,
             270: Image.Transpose.ROTATE_90}
    return image.transpose(table[angle])


def flip_horizontal(image: Image.Image) -> Image.Image:
    """水平镜像翻转。"""
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def rotate_mask(mask: np.ndarray, degrees: int = 0) -> np.ndarray:
    """蒙版顺时针旋转 90° 倍数；np.rot90 为逆时针。"""
    angle = normalize_rotation(degrees)
    if angle == 0 or mask is None:
        return mask
    return np.ascontiguousarray(np.rot90(mask, -angle // 90))


def flip_mask(mask: np.ndarray) -> np.ndarray:
    """蒙版水平翻转。"""
    return None if mask is None else np.ascontiguousarray(np.fliplr(mask))


def apply_transform(image: Image.Image, degrees: int = 0,
                    flip_h: bool = False, mask: np.ndarray = None):
    """一次性应用旋转+水平翻转，返回 (新图, 新蒙版)。"""
    out = rotate_image(image, degrees)
    out_mask = rotate_mask(mask, degrees)
    if flip_h:
        out = flip_horizontal(out)
        out_mask = flip_mask(out_mask)
    return out, out_mask
