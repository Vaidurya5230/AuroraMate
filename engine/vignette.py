"""暗角 / 晕影（engine 层）。

只压暗画面边缘，中心保持原样。输入是 (H, W, 3) 的 float32 数组（0~1），
输出同形状的新数组，绝不修改传入数据——和非破坏式编辑保持一致。

距离按图像对角线归一化：任意宽高比的照片，角点距离都是 1，
不会出现「宽图暗角被拉成细长椭圆」的问题。
"""

import numpy as np


def _smoothstep(edge0, edge1, x):
    """0~1 的平滑过渡，比线性渐变更自然，边缘没有硬边。"""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vignette_weight(height, width, radius=50, softness=50):
    """算出每个像素的暗角权重：中心 0，角点接近 1。"""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx + 0.5) / width * 2.0 - 1.0
    ny = (yy + 0.5) / height * 2.0 - 1.0
    distance = np.sqrt(nx * nx + ny * ny) / np.sqrt(2.0)

    # radius 越大，开始变暗的位置越靠内（暗角范围越大）
    inner = 0.75 - float(radius) / 100.0 * 0.5
    # softness 越大，从亮到暗的过渡越柔和
    feather = 0.05 + float(softness) / 100.0 * 0.45
    feather = min(feather, max(1.0 - inner, 0.05))
    return _smoothstep(inner, inner + feather, distance)


def apply_vignette(rgb, strength=0, radius=50, softness=50):
    """给 RGB 数组加暗角。strength/radius/softness 都是 0~100。"""
    out = np.array(rgb, dtype=np.float32, copy=True)
    try:
        strength = float(strength)
    except (TypeError, ValueError):
        strength = 0.0
    if strength <= 0.0:
        return out
    strength = min(strength, 100.0)

    height, width = out.shape[:2]
    weight = vignette_weight(height, width, radius, softness)
    # 最多压暗 85%，留一点亮度，避免边缘变成死黑
    factor = 1.0 - (strength / 100.0) * 0.85 * weight
    out *= factor[..., None]
    return np.clip(out, 0.0, 1.0)


def apply_vignette_to_image(image, strength=0, radius=50, softness=50,
                           full_size=None, offset=None):
    """PIL 版本：接收 RGB 图像，返回加过暗角的新图像。

    full_size=(宽, 高) 与 offset=(x, y) 用于局部区域渲染（ROI）：
    按整图坐标计算每个像素的暗角权重，保证和整图渲染的效果一致。
    """
    from PIL import Image

    from .image_io import to_bytes

    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32)
    arr = arr.reshape(h, w, 3) / 255.0
    if full_size is None:
        out = apply_vignette(arr, strength, radius, softness)
    else:
        try:
            strength_f = min(float(strength), 100.0)
        except (TypeError, ValueError):
            strength_f = 0.0
        if strength_f <= 0.0:
            out = arr.copy()
        else:
            fw, fh = float(full_size[0]), float(full_size[1])
            ox, oy = (float(offset[0]), float(offset[1])) if offset else (0.0, 0.0)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx + ox + 0.5) / fw * 2.0 - 1.0
            ny = (yy + oy + 0.5) / fh * 2.0 - 1.0
            distance = np.sqrt(nx * nx + ny * ny) / np.sqrt(2.0)
            inner = 0.75 - float(radius) / 100.0 * 0.5
            feather = 0.05 + float(softness) / 100.0 * 0.45
            feather = min(feather, max(1.0 - inner, 0.05))
            weight = _smoothstep(inner, inner + feather, distance)
            factor = 1.0 - (strength_f / 100.0) * 0.85 * weight
            out = np.clip(arr * factor[..., None], 0.0, 1.0)
    clipped = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", (w, h), clipped.tobytes())
