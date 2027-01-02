"""仿制图章（Clone Stamp）引擎（engine 层）。

仿照 Photoshop 的仿制图章：把画面某一处（源）的像素按固定偏移复制到
另一处（目标），用带软边的圆形笔刷涂抹，用来去掉小杂物/瑕疵又保留原纹理。

实现要点：
- 一笔内每个目标像素的源像素 = 目标像素 + 固定偏移（与笔刷同步移动），
  因此整笔先算出覆盖强度图（每个像素取沿途各印章的最大值），再一次性混合，
  同一笔里来回涂不会叠加变重；不透明度只在混合时乘一次（和 PS 观感一致）。
- 源像素超出画面边界的部分跳过，保持目标原像素不变。
- 只在笔刷包围盒内做数组运算，全分辨率大图上也不会整张图逐像素计算。
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

# 画笔参数默认值与范围（粗细按原图全分辨率像素计：直径）
DEFAULT_SIZE = 100
MIN_BRUSH_SIZE = 4
MAX_BRUSH_SIZE = 800
DEFAULT_HARDNESS = 50
DEFAULT_OPACITY = 100


def _densify(points, spacing):
    """把折线采样点按 spacing 像素间距插值成连续路径，保证快速拖动也不断笔。"""
    result = []
    if not points:
        return result
    prev_x, prev_y = float(points[0][0]), float(points[0][1])
    result.append((prev_x, prev_y))
    for item in points[1:]:
        x, y = float(item[0]), float(item[1])
        dx, dy = x - prev_x, y - prev_y
        dist = math.hypot(dx, dy)
        if dist >= 1e-6:
            steps = max(1, int(math.ceil(dist / spacing)))
            for i in range(1, steps + 1):
                result.append((prev_x + dx * i / steps, prev_y + dy * i / steps))
        prev_x, prev_y = x, y
    return result


def _stroke_coverage(points, radius, hardness, shape):
    """计算一笔的覆盖强度（0~1）与包围盒 (x0, y0, x1, y1)。

    覆盖图只覆盖包围盒，笔刷之外为 0；同一像素被多次盖到时取最大值。
    """
    height, width = int(shape[0]), int(shape[1])
    if width <= 0 or height <= 0 or not points:
        return None, None
    r = max(0.5, float(radius))
    spacing = max(0.75, r * 0.25)
    pts = _densify(points, spacing)

    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    for x, y in pts:
        if x - r - 1 < min_x:
            min_x = x - r - 1
        if x + r + 1 > max_x:
            max_x = x + r + 1
        if y - r - 1 < min_y:
            min_y = y - r - 1
        if y + r + 1 > max_y:
            max_y = y + r + 1
    bx0 = max(0, int(math.floor(min_x)))
    by0 = max(0, int(math.floor(min_y)))
    bx1 = min(width, int(math.ceil(max_x)) + 1)
    by1 = min(height, int(math.ceil(max_y)) + 1)
    if bx1 <= bx0 or by1 <= by0:
        return None, None

    coverage = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
    inner = min(1.0, max(0.0, float(hardness) / 100.0))
    # 硬度 100% 时保留约 1 像素的过渡，避免锯齿硬边
    span = max(1.0 - inner, 1.0 / max(r, 1.0))
    for x, y in pts:
        sx0 = max(bx0, int(math.floor(x - r - 1)))
        sx1 = min(bx1, int(math.ceil(x + r + 1)) + 1)
        sy0 = max(by0, int(math.floor(y - r - 1)))
        sy1 = min(by1, int(math.ceil(y + r + 1)) + 1)
        if sx0 >= sx1 or sy0 >= sy1:
            continue
        xx = np.arange(sx0, sx1, dtype=np.float32)[None, :] - float(x)
        yy = np.arange(sy0, sy1, dtype=np.float32)[:, None] - float(y)
        dist = np.sqrt(xx * xx + yy * yy) / r
        t = np.clip((1.0 - dist) / span, 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        view = coverage[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0]
        np.maximum(view, t, out=view)
    return coverage, (bx0, by0, bx1, by1)


def paint_clone_stroke(image, points, radius, offset, hardness=DEFAULT_HARDNESS,
                       opacity=DEFAULT_OPACITY, source=None, gain=1.0):
    """在 ``image`` 上仿制一笔并返回新 RGB 图像（不修改输入）。

    points:  笔刷中心经过的坐标序列 [(x, y), ...]，图像像素坐标（浮点）。
    radius:  笔刷半径（像素）。
    offset:  (dx, dy) 取样偏移：源像素 = 目标像素 + offset。
    hardness: 0~100，边缘过渡带宽度。
    opacity:  0~100，整笔的不透明度。
    source:  取样源图（PIL RGB，与 image 同尺寸）；None 表示从 image 自身取样。
    gain:     可选亮度系数（如镜头暗角校正位置差异），乘在取样的源像素上。
    """
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    if not points:
        return rgb.copy()
    width, height = rgb.size
    radius = max(0.5, float(radius))
    coverage, box = _stroke_coverage(points, radius, hardness, (height, width))
    if coverage is None or box is None:
        return rgb.copy()
    bx0, by0, bx1, by1 = box
    bw, bh = bx1 - bx0, by1 - by0

    src_rgb = rgb if source is None else source
    if src_rgb.mode != "RGB":
        src_rgb = src_rgb.convert("RGB")
    if src_rgb.size != (width, height):
        raise ValueError("仿制源图像尺寸必须与目标图像一致")

    dx = int(round(float(offset[0])))
    dy = int(round(float(offset[1])))
    # 目标包围盒平移到源图上的范围
    sx0, sy0 = bx0 + dx, by0 + dy
    sx1, sy1 = sx0 + bw, sy0 + bh
    vx0, vy0 = max(0, sx0), max(0, sy0)
    vx1, vy1 = min(width, sx1), min(height, sy1)
    if vx1 <= vx0 or vy1 <= vy0:
        return rgb.copy()

    opacity_f = max(0.0, min(100.0, float(opacity))) / 100.0
    if opacity_f <= 0.0:
        return rgb.copy()

    dst = np.array(rgb.crop((bx0, by0, bx1, by1)), dtype=np.float32)
    src = np.array(src_rgb.crop((vx0, vy0, vx1, vy1)), dtype=np.float32)
    # 裁剪后的源块在包围盒内的偏移
    tx0, ty0 = vx0 - sx0, vy0 - sy0
    tw, th = vx1 - vx0, vy1 - vy0
    alpha = (coverage[ty0:ty0 + th, tx0:tx0 + tw] * opacity_f)[:, :, None]
    if gain is not None and abs(float(gain) - 1.0) > 1e-6:
        src = src * float(gain)
    dst_view = dst[ty0:ty0 + th, tx0:tx0 + tw]
    dst[ty0:ty0 + th, tx0:tx0 + tw] = dst_view * (1.0 - alpha) + src * alpha

    out = rgb.copy()
    out.paste(
        Image.fromarray(np.clip(dst + 0.5, 0, 255).astype(np.uint8), "RGB"),
        (bx0, by0),
    )
    return out
