"""HSL 分区调色（engine 层）。

把颜色按色相分成 8 个区（红/橙/黄/绿/青/蓝/紫/洋红），每个区可单独调
色相、饱和度、明亮度。Lightroom 里的 HSL 面板就是这类功能。

实现思路（不需要额外依赖）：
1. RGB → HSV，算出每个像素的色相 H、饱和度 S、明度 V；
2. 按色相离各区中心的距离算权重，相邻颜色平滑过渡，不会出现硬边；
3. 把各区的调整量按权重混合后作用到这个像素；
4. HSV → RGB 返回新图。

和项目里其他调整函数一样：不修改传入的图，参数全 0 时原样返回。
"""

import numpy as np
from PIL import Image

# (内部键名, 界面显示名, 色相中心角度)
HSL_CHANNELS = (
    ("red", "红", 0),
    ("orange", "橙", 30),
    ("yellow", "黄", 60),
    ("green", "绿", 120),
    ("aqua", "青", 180),
    ("blue", "蓝", 240),
    ("purple", "紫", 280),
    ("magenta", "洋红", 320),
)
HUE_SPAN = 60.0   # 一个颜色区的影响半径（度），相邻区会在中间平滑交接
MAX_HUE_SHIFT = 30.0  # 色相滑杆 ±100 对应 ±30 度，避免一拉就变荧光色


def normalize_hsl_values(values):
    """把 HSL 参数整理成形状 (8, 3) 的整数数组，顺序同 HSL_CHANNELS。

    接受三种写法，方便界面、配方和调用方各自用最顺手的形式：
    - {"red": (h, s, l), "blue": (h, s, l), ...}
    - ((h, s, l), (h, s, l), ...)              共 8 组
    - (h, s, l, h, s, l, ...)                  共 24 个数
    缺省的颜色按 0 处理，超出 -100~100 的值截断。
    """
    out = np.zeros((len(HSL_CHANNELS), 3), dtype=np.int16)
    if values is None:
        return out
    if isinstance(values, dict):
        for i, (key, label, _hue) in enumerate(HSL_CHANNELS):
            item = values.get(key, values.get(label))
            if item is not None:
                out[i] = np.clip(_triple(item), -100, 100)
        return out
    seq = list(values)
    if len(seq) == len(HSL_CHANNELS) * 3:
        out = np.array(seq, dtype=np.float64).reshape(len(HSL_CHANNELS), 3)
    elif len(seq) == len(HSL_CHANNELS):
        out = np.array([_triple(item) for item in seq], dtype=np.float64)
    else:
        raise ValueError("HSL 参数需要 8 组 (色相, 饱和度, 明亮度) 或 24 个数字")
    return np.clip(np.rint(out), -100, 100).astype(np.int16)


def _triple(item):
    """把一组三元组校验成 3 个数字。"""
    if item is None:
        return (0, 0, 0)
    triple = tuple(item)
    if len(triple) != 3:
        raise ValueError("每个 HSL 颜色需要 3 个值：(色相, 饱和度, 明亮度)")
    return triple


def _rgb_to_hsv(arr):
    """RGB(0~255) → HSV，返回 H(0~1)、S(0~1)、V(0~1)。"""
    rgb = np.asarray(arr, dtype=np.uint8).astype(np.float32)
    rgb *= 1.0 / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    # 各通道最大时的候选色相；依次覆盖的顺序与旧实现一致（b > g > r）
    nz = delta > 1e-6
    safe_delta = np.where(nz, delta, 1.0)
    h = np.where(maxc == r, ((g - b) / safe_delta) % 6.0, 0.0)
    h = np.where(maxc == g, (b - r) / safe_delta + 2.0, h)
    h = np.where(maxc == b, (r - g) / safe_delta + 4.0, h)
    h = np.where(nz, h, 0.0)
    h *= 1.0 / 6.0
    s = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)
    return h.astype(np.float32, copy=False), s.astype(np.float32, copy=False), maxc


def _hsv_to_rgb(h, s, v):
    """HSV → RGB(0~255)，返回 float32 数组（调用方负责截断）。

    用分段无分支公式：每个通道的偏移不同，避免逐区间生成布尔掩码。
    """
    h = np.mod(h, 1.0) * 6.0
    vs = v * s
    # 红通道偏移 0，绿通道 2/3，蓝通道 1/3（与 h 同单位：1 对应 60°）
    pr = np.abs(h - 3.0)
    pg = np.abs(np.mod(h + 4.0, 6.0) - 3.0)
    pb = np.abs(np.mod(h + 2.0, 6.0) - 3.0)
    out = np.empty(v.shape + (3,), dtype=np.float32)
    out[:, :, 0] = v - vs * np.clip(2.0 - pr, 0.0, 1.0)
    out[:, :, 1] = v - vs * np.clip(2.0 - pg, 0.0, 1.0)
    out[:, :, 2] = v - vs * np.clip(2.0 - pb, 0.0, 1.0)
    out *= 255.0
    return out


def _hue_weights(h, s):
    """每个像素对 8 个颜色区的权重，形状 (高, 宽, 8)。"""
    hue_deg = h * 360.0
    weights = np.zeros(h.shape + (len(HSL_CHANNELS),), dtype=np.float32)
    for i, (_key, _label, center) in enumerate(HSL_CHANNELS):
        dist = np.abs(hue_deg - center)
        dist = np.minimum(dist, 360.0 - dist)  # 色相环首尾相连
        weights[:, :, i] = np.clip(1.0 - dist / HUE_SPAN, 0.0, 1.0)
    # 灰度/接近灰度的像素没有明确的色相，不参与 HSL 调整
    weights *= np.clip((s - 0.02) / 0.10, 0.0, 1.0)[:, :, None]
    return weights


def adjust_hsl(image: Image.Image, values=None) -> Image.Image:
    """按颜色分区调色。values 见 normalize_hsl_values。"""
    params = normalize_hsl_values(values)
    if not np.any(params):
        return image.copy()

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, s, v = _rgb_to_hsv(rgb)
    # 只计算真正有调整的颜色通道：常见只调 1~2 个颜色时能省掉大部分权重运算
    active_indices = [i for i in range(len(HSL_CHANNELS)) if np.any(params[i])]
    hue_deg = h * 360.0
    sat_mask = np.clip((s - 0.02) / 0.10, 0.0, 1.0)
    total = None
    hue_acc = sat_acc = val_acc = None
    for i in active_indices:
        center = HSL_CHANNELS[i][2]
        dist = np.abs(hue_deg - center)
        dist = np.minimum(dist, 360.0 - dist)
        weight = np.clip(1.0 - dist / HUE_SPAN, 0.0, 1.0)
        weight *= sat_mask
        if total is None:
            total = weight
        else:
            total = total + weight
        ph, ps, pv = (float(x) for x in params[i])
        if ph:
            term = weight * ph
            hue_acc = term if hue_acc is None else hue_acc + term
        if ps:
            term = weight * ps
            sat_acc = term if sat_acc is None else sat_acc + term
        if pv:
            term = weight * pv
            val_acc = term if val_acc is None else val_acc + term

    if total is None:
        return image.copy()
    active = total > 1e-6
    if not np.any(active):
        return image.copy()

    # 每个像素按权重混合各区域的调整量；只调一个颜色时，
    # 交界处的像素自然只吃到你设定强度的一部分，不会有锯齿。
    safe_total = np.where(active, total, 1.0)
    new_h = h
    if hue_acc is not None:
        hue_delta = hue_acc / safe_total
        new_h = np.where(active, h + hue_delta / 100.0 * MAX_HUE_SHIFT / 360.0, h)
    new_s = s
    if sat_acc is not None:
        sat_delta = sat_acc / safe_total
        new_s = np.where(active, s * (1.0 + sat_delta / 100.0), s)
    new_v = v
    if val_acc is not None:
        val_delta = val_acc / safe_total
        new_v = np.where(active, v * (1.0 + val_delta / 100.0), v)
    out = _hsv_to_rgb(new_h, np.clip(new_s, 0, 1), np.clip(new_v, 0, 1))
    out = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    return Image.fromarray(out, "RGB")
