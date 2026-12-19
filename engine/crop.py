"""裁剪模块（engine 层）。

纯计算：按比例算裁剪框、执行裁剪。不碰任何界面。
"""

from PIL import Image

import numpy as np


def fit_ratio_box(image_size, ratio_w, ratio_h):
    """在图片内放一个指定宽高比的最大矩形。

    返回 (x, y, w, h)，单位是图片像素。
    """
    img_w, img_h = image_size
    if ratio_w <= 0 or ratio_h <= 0:
        return (0, 0, img_w, img_h)
    target = ratio_w / ratio_h
    img_ratio = img_w / img_h
    if img_ratio > target:
        # 图片更宽：以高为准
        h = img_h
        w = int(round(h * target))
    else:
        # 图片更高：以宽为准
        w = img_w
        h = int(round(w / target))
    w, h = max(1, w), max(1, h)
    x = (img_w - w) // 2
    y = (img_h - h) // 2
    return (x, y, w, h)


def apply_crop(image, box):
    """按 box (x, y, w, h) 裁剪图像，返回新图。"""
    x, y, w, h = box
    x = max(0, min(x, image.width - 1))
    y = max(0, min(y, image.height - 1))
    w = max(1, min(w, image.width - x))
    h = max(1, min(h, image.height - y))
    return image.crop((x, y, x + w, y + h))


def crop_mask(mask, box):
    """把蒙版按同样的 box 裁剪，供局部调整在裁剪后继续用。"""
    if mask is None:
        return None
    x, y, w, h = box
    x = max(0, min(x, mask.shape[1] - 1))
    y = max(0, min(y, mask.shape[0] - 1))
    w = max(1, min(w, mask.shape[1] - x))
    h = max(1, min(h, mask.shape[0] - y))
    return np.array(mask[y:y + h, x:x + w], dtype=np.float32)


# 常用比例预设：名称 -> (宽, 高)
PRESETS = {
    "自由": (0, 0),
    "1:1": (1, 1),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
}
