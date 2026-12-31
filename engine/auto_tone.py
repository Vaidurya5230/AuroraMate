"""自动色调（engine 层）：一键拉伸动态范围、校正伽马与轻微偏色。

估计出的参数是可保存的 6 元组 [黑场, 白场, 伽马UI, R增益, G增益, B增益]
（增益归一到 G=1），因此能进历史、能存配方、能撤销，而不是一次性的黑箱操作。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .extra import normalize_auto_tone
from .image_io import to_bytes

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def estimate_auto_tone(image: Image.Image) -> list:
    """根据画面统计估计自动色调参数。"""
    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)
    # 大图抽样统计即可，结果稳定且快
    step = max(1, int(np.sqrt(arr.shape[0] * arr.shape[1] / 60000)))
    sample = arr[::step, ::step, :].reshape(-1, 3)
    luma = sample @ LUMA

    black = float(np.percentile(luma, 0.5))
    white = float(np.percentile(luma, 99.5))
    if white - black < 25:
        black, white = 0.0, 255.0
    black = int(np.clip(round(black), 0, 200))
    white = int(np.clip(round(white), black + 20, 255))

    # 亮度整体偏暗就提亮中间调（gamma>1），过亮则压回
    mean = float(np.mean(luma))
    mid = 0.5 * (black + white)
    ratio = max(0.35, min(2.2, mid / max(20.0, mean)))
    gamma_ui = int(np.clip(round(100 * (ratio ** 0.55)), 50, 180))

    # 灰世界：取亮度较高的 30% 像素算 RGB 均值，避免暗部噪点带偏。
    # 增益以绿通道为基准做「反比」校正：偏红的通道压回去，偏弱的通道提上来
    # （与 engine.white_balance 的方向一致，否则偏色会越调越重）。
    bright = sample[luma >= np.percentile(luma, 70)]
    means = np.mean(bright, axis=0)
    ref = max(1.0, float(means[1]))
    gains = np.clip(ref / np.maximum(means, 1.0), 0.7, 1.4)
    gains = np.round(gains, 4).tolist()

    return normalize_auto_tone([black, white, gamma_ui] + gains)


def apply_auto_tone(image: Image.Image, params=None, strength: int = 100) -> Image.Image:
    """按已保存的自动色调参数处理图像；strength 用于按强度混合。"""
    spec = normalize_auto_tone(params)
    if spec is None:
        return image.copy()
    blend = max(0.0, min(1.0, float(strength) / 100.0))
    if blend <= 0:
        return image.copy()

    from .levels import levels_lut

    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)
    gains = np.array([
        1.0 + (spec[3 + i] - 1.0) * blend for i in range(3)
    ], dtype=np.float32)[None, None, :]
    balanced = np.clip(arr * gains, 0, 255)

    # 色阶部分也按 blend 从恒等插值过去
    full_lut = levels_lut([spec[0], spec[1], spec[2], 0, 255])
    identity = np.arange(256, dtype=np.float32)
    lut = identity * (1.0 - blend) + full_lut * blend
    out = lut[balanced.astype(np.uint8)].astype(np.uint8)
    return Image.frombytes("RGB", (w, h), out.tobytes())
