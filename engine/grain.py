"""胶片颗粒（engine 层）。

和「随机加白噪声」的区别：
1. 噪声来自一块可无缝平铺的 tile，先低通滤波再叠细噪，颗粒有团块感；
2. 按亮度加权——暗部颗粒明显，亮部收敛，符合真实胶片特性；
3. R/G/B 共用同一份噪声，只有轻微通道差异，不会出现彩色噪点；
4. 随机种子固定，预览和全分辨率导出用的是同一份颗粒，不会「导出后跳一下」。

输入是 (H, W, 3) 的 float32 数组（0~1），输出同形状的新数组。
大图按行分块处理，避免一次性分配几百 MB 的临时数组。
"""

import numpy as np

GRAIN_SEED = 20261221
# 512 的基础 tile 给「粗颗粒」留出足够大的平铺周期，避免大面积纯色下看出重复网格
_TILE_SIZE = 512
_CHUNK_ROWS = 256
# 颗粒大小 1~4 对应的平铺边长（像素）：在 512 基础噪声图上逐级放大，
# 数值越大颗粒越粗、平铺周期越大（最小 512px，避免大面积纯色出现重复网格）
_SIZE_CELLS = {1: 512, 2: 640, 3: 800, 4: 1024}
_cache = {}


def grain_cell(size) -> int:
    """把界面上的颗粒大小 1~4 映射成平铺边长：越大越粗，周期不小于 512px。"""
    try:
        key = int(size)
    except (TypeError, ValueError):
        key = 2
    key = max(1, min(4, key))
    return _SIZE_CELLS[key]


def _base_tile(seed):
    """生成一块可无缝平铺的噪声 tile，值为 -1~1。"""
    key = ("base", seed)
    if key in _cache:
        return _cache[key]

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((_TILE_SIZE, _TILE_SIZE)).astype(np.float32)
    # 循环 FFT 天然周期可平铺；低通让颗粒成团，再叠一点细噪保留颗粒感
    spectrum = np.fft.fft2(white)
    fy = np.fft.fftfreq(_TILE_SIZE)[:, None]
    fx = np.fft.fftfreq(_TILE_SIZE)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    lowpass = np.exp(-0.5 * (radius / 0.20) ** 2).astype(np.float32)
    soft = np.fft.ifft2(spectrum * lowpass).real.astype(np.float32)
    fine = rng.standard_normal((_TILE_SIZE, _TILE_SIZE)).astype(np.float32)
    tile = 0.7 * soft + 0.3 * fine
    tile /= float(np.max(np.abs(tile))) + 1e-6
    _cache[key] = tile
    return tile


def _scaled_tile(seed, cell):
    """把基础 tile 缩放到指定边长（相邻边界仍保持平铺）。"""
    cell = max(8, int(cell))
    key = ("scaled", seed, cell)
    if key in _cache:
        return _cache[key]
    from PIL import Image

    base = _base_tile(seed)
    image = Image.fromarray(
        np.clip((base + 1.0) * 127.5, 0, 255).astype(np.uint8), "L"
    )
    if cell != _TILE_SIZE:
        image = image.resize((cell, cell), Image.BILINEAR)
    tile = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    _cache[key] = tile
    return tile


def apply_grain(rgb, strength=0, size=2, colorize=0, seed=GRAIN_SEED, offset=None,
                scale=1.0):
    """给 RGB 数组加胶片颗粒。

    strength: 0~100，0 时返回恒等副本
    size:     1~4，数值越大颗粒越粗
    colorize: 0~100，通道间的差异程度，0 为纯中性颗粒
    offset:   (x, y) 为该数组在整图中的像素偏移（局部区域渲染时保持颗粒平铺对齐）
    """
    out = np.array(rgb, dtype=np.float32, copy=True)
    try:
        strength = float(strength)
    except (TypeError, ValueError):
        strength = 0.0
    if strength <= 0.0:
        return out
    strength = min(strength, 100.0)

    try:
        size = max(1, min(4, int(size)))
    except (TypeError, ValueError):
        size = 2
    try:
        colorize = max(0.0, min(100.0, float(colorize))) / 100.0
    except (TypeError, ValueError):
        colorize = 0.0

    height, width = out.shape[:2]
    # 颗粒相对大小固定：预览图和全分辨率图的颗粒观感一致。
    # cell 随 size 增大而增大（把基础噪声图放大），因此 size 越大颗粒越粗，
    # 而不是把噪声图缩小后高频重复平铺。
    # scale < 1（局部区域按比例缩小渲染）时颗粒同步缩小，保持相对画面的粗细一致
    cell = max(8, int(round(grain_cell(size) * max(0.05, float(scale or 1.0)))))
    tile = _scaled_tile(seed, cell)
    chroma = _scaled_tile(seed + 1, cell) if colorize > 0 else None
    ox, oy = (int(round(offset[0])), int(round(offset[1]))) if offset else (0, 0)
    xx = (np.arange(width) + ox) % cell
    scale = (strength / 100.0) * 0.30

    for y0 in range(0, height, _CHUNK_ROWS):
        y1 = min(height, y0 + _CHUNK_ROWS)
        yy = (np.arange(y0, y1) + oy) % cell
        noise = tile[yy[:, None], xx[None, :]]

        chunk = out[y0:y1]
        luma = chunk[..., 0] * 0.299 + chunk[..., 1] * 0.587 + chunk[..., 2] * 0.114
        weight = (0.25 + 0.75 * np.clip(1.0 - luma, 0.0, 1.0) ** 1.5) * scale

        chunk[..., 0] += noise * weight * (1.0 + 0.25 * colorize)
        chunk[..., 1] += noise * weight
        chunk[..., 2] += noise * weight * (1.0 - 0.25 * colorize)
        if chroma is not None:
            tint = chroma[yy[:, None], xx[None, :]] * weight * (0.30 * colorize)
            chunk[..., 0] += tint
            chunk[..., 2] -= tint

    return np.clip(out, 0.0, 1.0)


def apply_grain_to_image(image, strength=0, size=2, colorize=0, seed=GRAIN_SEED,
                         offset=None, scale=1.0):
    """PIL 版本：接收 RGB 图像，返回加过颗粒的新图像。"""
    from PIL import Image

    from .image_io import to_bytes

    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32)
    arr = arr.reshape(h, w, 3) / 255.0
    out = apply_grain(arr, strength, size, colorize, seed, offset=offset, scale=scale)
    clipped = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", (w, h), clipped.tobytes())
