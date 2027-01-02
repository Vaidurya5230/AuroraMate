"""景深镜头模糊（类 Lightroom Lens Blur）。

按深度图（1 = 近）对失焦区域做可变半径的光斑模糊：
- 「焦点位置 / 对焦范围」决定清晰的景深带，带外按距离平滑增大模糊半径；
- 「光斑形状」支持圆形与 5~8 叶光圈多边形；
- 「高光增强」让失焦的亮部形成更明显的光斑；
- 算法：把图缩到工作分辨率，按半径分 K 档做小核卷积（圆盘 / 正多边形核），
  按每像素半径在相邻档之间线性混合，再放回原尺寸并与原始清晰图按景深掩码合成——
  模糊区本来就在焦外，放大不会损失细节；清晰区保留原始像素不做任何降采样。
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image

BOKEH_SHAPES = ("circle", "blade5", "blade6", "blade7", "blade8")
BOKEH_LABELS = {
    "circle": "圆形",
    "blade5": "五边形光圈",
    "blade6": "六边形光圈",
    "blade7": "七边形光圈",
    "blade8": "八边形光圈",
}
DEFAULT_LENS_BLUR = {
    "amount": 50,       # 模糊量 0~100（0 等于关闭）
    "focus": 0,         # 对焦位置偏移 -100~100（负=更远，正=更近）
    "range": 35,        # 对焦范围 0~100（越大景深越深、清晰区域越宽）
    "highlights": 30,   # 高光光斑增强 0~100
    "bokeh": "circle",  # 光斑形状
    "focus_point": None,  # 点击画面选取焦点时的位置 [x, y]（0~1，供界面显示）
}

BLUR_LEVELS = 6            # 半径分档数（相邻档线性混合）
MAX_BLUR_RATIO = 0.022     # 最大模糊半径 / 图像对角线（模糊量 100% 时）
WORK_MAX_EDGE = 800        # 模糊计算的工作分辨率上限（长边）
HIGHLIGHT_START = 0.72     # 高光增强的亮度阈值
HIGHLIGHT_GAIN = 0.9       # 高光增强 100% 时光斑亮度（相对最亮高光）
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _clamp_int(value, low, high, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return int(max(low, min(high, round(number))))


def normalize_lens_blur(value) -> dict | None:
    """整理镜头模糊参数；模糊量为 0 或不是字典时返回 None（关闭）。"""
    if not isinstance(value, dict):
        return None
    amount = _clamp_int(value.get("amount", 0), 0, 100, 0)
    if amount <= 0:
        return None
    bokeh = str(value.get("bokeh") or "circle")
    if bokeh not in BOKEH_SHAPES:
        bokeh = "circle"
    focus_point = None
    point = value.get("focus_point")
    if isinstance(point, (list, tuple)) and len(point) == 2:
        try:
            px, py = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            px = py = float("nan")
        if px == px and py == py:
            focus_point = [round(max(0.0, min(1.0, px)), 4),
                           round(max(0.0, min(1.0, py)), 4)]
    return {
        "amount": amount,
        "focus": _clamp_int(value.get("focus", 0), -100, 100, 0),
        "range": _clamp_int(value.get("range", 35), 0, 100, 35),
        "highlights": _clamp_int(
            value.get("highlights", DEFAULT_LENS_BLUR["highlights"]),
            0, 100, DEFAULT_LENS_BLUR["highlights"],
        ),
        "bokeh": bokeh,
        "focus_point": focus_point,
    }


def focus_center(params: dict) -> float:
    """焦点在归一化深度（0 远 ~ 1 近）里的中心位置。"""
    return 0.5 + (float(params.get("focus", 0)) / 100.0) * 0.5


def blur_factor(depth, params: dict) -> np.ndarray:
    """按深度图算每像素的模糊强度（0 = 清晰，1 = 最大模糊）。"""
    center = focus_center(params)
    half = (float(params.get("range", 35)) / 100.0) * 0.5
    transition = max(0.05, 0.22 * (1.0 - half))
    dist = np.abs(np.asarray(depth, dtype=np.float32) - center)
    t = np.clip((dist - half) / transition, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


@lru_cache(maxsize=256)
def _kernel(shape: str, radius: float):
    """生成光盘 / 正多边形核的位移与权重（权重和为 1）。"""
    r = float(radius)
    n = int(math.ceil(r)) + 1
    ys, xs = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    if shape == "circle":
        dist = np.hypot(xs, ys)
        weight = np.clip(r - dist + 0.5, 0.0, 1.0)
    else:
        blades = int(shape.replace("blade", "") or 6)
        apothem = r * math.cos(math.pi / blades)
        signed = np.full(xs.shape, 1e9, dtype=np.float32)
        for i in range(blades):
            angle = 2.0 * math.pi * i / blades + (math.pi / blades if blades % 2 == 0 else 0.0)
            signed = np.minimum(signed, apothem - (xs * math.cos(angle) + ys * math.sin(angle)))
        weight = np.clip(signed + 0.5, 0.0, 1.0)
    weight = weight.astype(np.float64)
    total = float(weight.sum())
    if total <= 1e-9:
        return ((0, 0, 1.0),)
    weight /= total
    mask = weight > 1e-5
    return tuple(
        (int(dy), int(dx), float(w))
        for dy, dx, w in zip(ys[mask].astype(int), xs[mask].astype(int), weight[mask])
    )


def _resize_float_channel(arr: np.ndarray, size, resample) -> np.ndarray:
    return np.asarray(
        Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32), "F").resize(size, resample),
        dtype=np.float32,
    )


def _resize_channels(img: np.ndarray, size, resample) -> np.ndarray:
    return np.stack(
        [_resize_float_channel(img[..., c], size, resample) for c in range(img.shape[-1])],
        axis=-1,
    )


def _blur_level(img: np.ndarray, radius: float, shape: str) -> np.ndarray:
    """对 float32 H×W×C 图像做半径为 radius 的光斑模糊（大半径先降采样再卷积）。"""
    if radius < 0.35:
        return img
    h, w = img.shape[:2]
    target = 2.2 if shape == "circle" else 3.0
    downsample = max(2, int(round(radius / target)))
    downsample = min(downsample, max(1, min(h, w) // 8))
    if downsample > 1:
        sw = max(2, int(round(w / downsample)))
        sh = max(2, int(round(h / downsample)))
        small = _resize_channels(img, (sw, sh), Image.Resampling.BOX)
        actual_r = radius * (sw / float(w))
    else:
        small = img
        actual_r = radius
    kernel = _kernel(shape, round(actual_r, 3))
    pad = max(1, int(math.ceil(actual_r)) + 1)
    padded = np.pad(small, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    sh, sw = small.shape[:2]
    out = np.zeros_like(small)
    for dy, dx, weight in kernel:
        out += weight * padded[pad + dy:pad + dy + sh, pad + dx:pad + dx + sw]
    if downsample > 1:
        out = _resize_channels(out, (w, h), Image.Resampling.BICUBIC)
    return out


def apply_lens_blur(image: Image.Image, params, depth) -> Image.Image:
    """按深度图对图像应用镜头模糊；params 无效或深度为空时返回副本。"""
    spec = normalize_lens_blur(params)
    if spec is None or depth is None:
        return image.copy()
    rgb = image.convert("RGB")
    width, height = rgb.size
    depth_arr = np.asarray(
        Image.fromarray(np.ascontiguousarray(np.asarray(depth, dtype=np.float32), dtype=np.float32), "F")
        .resize((width, height), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    depth_arr = np.clip(depth_arr, 0.0, 1.0)
    factor = blur_factor(depth_arr, spec)
    if float(factor.max()) <= 1e-4:
        return image.copy()

    diagonal = math.hypot(width, height)
    max_radius = MAX_BLUR_RATIO * diagonal * spec["amount"] / 100.0
    if max_radius < 0.5:
        return image.copy()

    scale = min(1.0, WORK_MAX_EDGE / float(max(width, height)))
    work_w = max(8, int(round(width * scale)))
    work_h = max(8, int(round(height * scale)))
    # 先降到工作分辨率再做浮点运算：大图导出时不生成全分辨率浮点数组，省内存也快
    if scale < 1.0:
        work_rgb = rgb.resize((work_w, work_h), Image.Resampling.BOX)
        work_factor = np.clip(
            _resize_float_channel(factor, (work_w, work_h), Image.Resampling.BILINEAR),
            0.0, 1.0,
        )
    else:
        work_rgb = rgb
        work_factor = factor
    work = np.asarray(work_rgb, dtype=np.float32) / 255.0
    work_max_radius = max_radius * scale

    # 高光增强：把高光权重作为第 4 通道一起模糊，按模糊后的权重在失焦处重新铺出
    # 与光斑同形状的亮斑（直接按原图亮度模糊会把小高光摊得很暗，看不出光斑）
    boost = spec["highlights"] / 100.0
    if boost > 0:
        luma = work @ _LUMA
        highlight = np.clip((luma - HIGHLIGHT_START) / (1.0 - HIGHLIGHT_START), 0.0, 1.0)
        if float(highlight.max()) > 1e-4:
            stack = np.concatenate([work, highlight[..., None]], axis=-1)
            hl_sum = float((highlight * luma).sum())
            hl_weight = float(highlight.sum())
            target_luma = hl_sum / max(1e-6, hl_weight)
        else:
            stack = None
    else:
        stack = None

    levels = BLUR_LEVELS
    out = work
    for k in range(1, levels + 1):
        radius = work_max_radius * k / levels
        if stack is not None:
            blurred = _blur_level(stack, radius, spec["bokeh"])
            level = blurred[..., :3]
            hl_blur = blurred[..., 3]
            peak = float(hl_blur.max())
            if peak > 1e-5:
                strength = np.clip(hl_blur / peak, 0.0, 1.0) * boost
                base_luma = level @ _LUMA
                # 用模糊后的局部色相铺光斑，亮度按高光强度与增强量决定
                color = level / np.clip(base_luma, 0.04, None)[..., None]
                level = level + np.clip(color, 0.0, 1.5) * (
                    target_luma * HIGHLIGHT_GAIN * strength[..., None]
                )
        else:
            level = _blur_level(work, radius, spec["bokeh"])
        alpha = np.clip(work_factor * levels - (k - 1), 0.0, 1.0)
        out = out + (level - out) * alpha[..., None]

    np.clip(out, 0.0, 1.0, out=out)
    blur_small = Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGB")
    if scale < 1.0:
        blur_full = blur_small.resize((width, height), Image.Resampling.BICUBIC)
    else:
        blur_full = blur_small
    # 清晰区（factor≈0）完全保留原始像素；进入失焦区后平滑过渡到模糊结果
    mask = np.clip(factor * levels * 2.0, 0.0, 1.0)
    mask_img = Image.fromarray((mask * 255.0 + 0.5).astype(np.uint8), "L")
    return Image.composite(blur_full, rgb, mask_img)
