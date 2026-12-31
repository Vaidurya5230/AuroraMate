"""蒙版模块（engine 层）。

蒙版是一张和图片同尺寸的灰度图，值 0~1：
0 = 调整完全不生效（保留原图），1 = 调整完全生效，中间值 = 部分生效。

局部调整的本质：把“全局调整后的图”和“原图”按蒙版权重混合。
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .image_io import to_bytes


def _empty_mask(size):
    w, h = size
    return np.zeros((h, w), dtype=np.float32)


def linear_gradient_mask(size, start, end, invert=False):
    """线性渐变蒙版：沿 start→end 方向从黑渐变到白。

    start/end 是图片坐标 (x, y)。垂直方向的蒙版值一致。
    invert=True 时反向（起点白、终点黑）。
    """
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    vx, vy = end[0] - start[0], end[1] - start[1]
    length2 = vx * vx + vy * vy
    if length2 == 0:
        return np.ones((h, w), dtype=np.float32) if invert else _empty_mask(size)
    # 每个像素在 start→end 向量上的投影比例
    t = ((xx - start[0]) * vx + (yy - start[1]) * vy) / length2
    t = np.clip(t, 0, 1)
    return (1.0 - t) if invert else t


def radial_gradient_mask(size, center, radius, feather=0.6, invert=False):
    """径向渐变蒙版：中心白、边缘黑，羽化过渡。

    center 是图片坐标 (x, y)，radius 是半径像素。
    feather 是羽化占比（0=硬边，1=从中心平滑到边缘）。
    """
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2)
    inner = radius * (1.0 - feather)
    if radius <= 0:
        return _empty_mask(size)
    t = np.clip((radius - dist) / max(radius - inner, 1e-6), 0, 1)
    t = t * t * (3 - 2 * t)  # smoothstep，过渡更自然
    return (1.0 - t) if invert else t


def polygon_mask(size, points, feather=0.0):
    """套索选区蒙版：把闭合多边形（图片坐标）内部填成 1，外部 0。

    points 少于 3 个时返回全 0；feather>0 时对边缘做轻微高斯羽化。
    """
    w, h = size
    img = Image.new("L", (w, h), 0)
    if points and len(points) >= 3:
        draw = ImageDraw.Draw(img)
        draw.polygon([(float(x), float(y)) for x, y in points], fill=255)
    if feather and float(feather) > 0:
        img = img.filter(ImageFilter.GaussianBlur(float(feather)))
    return np.asarray(img, dtype=np.float32) / 255.0


def paint_on_mask(mask, x, y, radius, hardness=0.5, erase=False):
    """在蒙版上画一个圆形笔刷（原地修改 mask，返回 mask）。

    用 max 累积，避免反复涂同一处导致数值溢出。
    hardness=1 硬边实心，hardness=0 从中心到边缘柔和过渡。
    erase=True 时改为擦除（把蒙版该处往 0 压）。
    """
    h, w = mask.shape
    r = max(1, int(radius))
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    if x0 >= x1 or y0 >= y1:
        return mask
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
    # 硬度决定过渡起点：硬度越高，过渡带越窄；0 时从中心到边缘全程柔和衰减
    span = max(1e-6, 1.0 - float(hardness))
    t = np.clip((1.0 - dist) / span, 0, 1)
    t = t * t * (3 - 2 * t)
    if erase:
        region = mask[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = np.minimum(region, 1.0 - t)
    else:
        region = mask[y0:y1, x0:x1]
        mask[y0:y1, x0:x1] = np.maximum(region, t)
    return mask


def apply_mask(original, adjusted, mask):
    """按蒙版把调整后图像和原图混合，返回新图。

    mask 是 0~1 的二维数组，尺寸需与图像一致。
    """
    m = np.clip(mask, 0, 1)[:, :, np.newaxis]
    orig = np.frombuffer(to_bytes(original), dtype=np.uint8).astype(np.float32)
    adj = np.frombuffer(to_bytes(adjusted), dtype=np.uint8).astype(np.float32)
    w, h = original.size
    orig = orig.reshape(h, w, 3)
    adj = adj.reshape(h, w, 3)
    out = orig * (1.0 - m) + adj * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def mask_to_image(mask):
    """把蒙版数组转成可视化的灰度图（0→黑，1→白）。"""
    return Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
