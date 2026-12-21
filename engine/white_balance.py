"""一键白平衡（engine 层）。

思路：在一张偏色的照片里，总有一些物体本来应该是中性色（白墙、灰地面、
阴天天空、衣服等）。找出这些“应该灰但不是灰”的像素，看它们整体偏了多少，
再给 R/G/B 三个通道各乘一个补偿系数，把偏色拉回来。

这属于画面级的自动白平衡：JPEG 和 RAW 解码后的图都能用。
RAW 底层的白平衡参数仍在 RAW 参数区单独控制，两者互不覆盖。
"""

import numpy as np
from PIL import Image

MIN_GAIN = 0.5   # 单通道最多压到一半，避免把正常颜色压死
MAX_GAIN = 2.0   # 单通道最多放大一倍，避免噪点和色块被炸出来
LUMA_LOW = 10    # 忽略最暗的 10%（死黑区域没有可靠颜色信息）
LUMA_HIGH = 95   # 忽略最亮的 5%（过曝区域同样不可靠）
MIN_RATIO = 0.01 # 至少要有 1% 的像素参与估算，否则样本太少


def normalize_gains(gains):
    """把增益整理成以 G=1 为基准的三元组 (R, G, B)。

    配方/from history 里可能读到坏数据，这里统一截断并归一化，
    保证后续渲染不会因为 0 或负数出现除零。
    """
    if gains is None:
        return None
    values = tuple(float(v) for v in gains)
    if len(values) != 3:
        raise ValueError("白平衡增益需要 R/G/B 三个数字")
    safe = [v if v == v else 1.0 for v in values]  # NaN 当作 1
    reference = safe[1] if safe[1] > 1e-6 else 1.0
    # 先按绿通道归一化，再截断到合理范围，避免整体亮度被增益抬走
    out = tuple(np.clip(v / reference, MIN_GAIN, MAX_GAIN) for v in safe)
    return tuple(round(float(v), 4) for v in out)


def _neutral_mask(arr, tolerance):
    """在中间亮度区域里找“接近灰”的像素。"""
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = r * 0.299 + g * 0.587 + b * 0.114
    lo, hi = np.percentile(luma, (LUMA_LOW, LUMA_HIGH))
    sample = (luma >= lo) & (luma <= hi)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    spread = (mx - mn) / np.maximum(mx, 1.0)
    return sample & (spread <= tolerance)


def estimate_white_balance(image: Image.Image):
    """估算一张图的白平衡增益，返回 (R, G, B)，以 G 为 1。"""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    count = arr.shape[0] * arr.shape[1]

    # 先找“中性且亮度适中”的像素；找不到就逐步放宽条件。
    neutral = _neutral_mask(arr, 0.40)
    if np.count_nonzero(neutral) < count * MIN_RATIO:
        neutral = _neutral_mask(arr, 0.70)
    if np.count_nonzero(neutral) < count * MIN_RATIO:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = r * 0.299 + g * 0.587 + b * 0.114
        lo, hi = np.percentile(luma, (LUMA_LOW, LUMA_HIGH))
        neutral = (luma >= lo) & (luma <= hi)
    if np.count_nonzero(neutral) < count * MIN_RATIO:
        neutral = np.ones(arr.shape[:2], dtype=bool)

    means = arr[neutral].mean(axis=0)
    if np.any(means < 1.0):  # 极端全黑/全白图，不做校正
        return (1.0, 1.0, 1.0)
    green = means[1] if means[1] > 1.0 else float(means.mean())
    gains = tuple(np.clip(green / np.maximum(means, 1.0), MIN_GAIN, MAX_GAIN))
    return normalize_gains(gains)


def apply_white_balance(image: Image.Image, gains, strength=1.0) -> Image.Image:
    """把白平衡增益套用到图像；gains=None 或 (1,1,1) 时原样返回副本。"""
    gains = normalize_gains(gains)
    if gains is None:
        return image.copy()
    strength = float(np.clip(strength, 0.0, 1.0))
    mixed = tuple(1.0 + (g - 1.0) * strength for g in gains)
    if all(abs(g - 1.0) < 1e-6 for g in mixed):
        return image.copy()
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = arr * np.array(mixed, dtype=np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def describe_gains(gains):
    """给用户看的一行文字，例如：R×0.88 G×1.00 B×1.12。"""
    gains = normalize_gains(gains) or (1.0, 1.0, 1.0)
    return " ".join(f"{c}×{g:.2f}" for c, g in zip("RGB", gains))
