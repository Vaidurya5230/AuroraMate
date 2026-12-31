"""直方图计算模块（engine 层）。

统计图像里 R/G/B 三个通道各有多少像素落在 0~255 的每个亮度上。
返回值可供界面绘制，纯计算、不碰任何界面代码。
"""

import numpy as np
from PIL import Image

from .image_io import to_bytes


def compute_histogram(image: Image.Image) -> np.ndarray:
    """返回形状为 (3, 256) 的数组：三行分别是 R/G/B 通道的像素计数。

    下标是亮度值（0 最暗，255 最亮），值是该亮度上的像素个数。
    """
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).reshape(-1, 3)
    channels = []
    for ch in range(3):
        counts = np.bincount(arr[:, ch], minlength=256)
        channels.append(counts)
    return np.array(channels, dtype=np.int64)


def smooth_histogram(hist, sigma: float = 3.0) -> np.ndarray:
    """高斯平滑直方图（仅用于界面显示，不改变统计数据）。

    调色映射（色阶/曲线/影调）会把 256 个亮度档压到更少的输出档上，
    直方图因此出现规律的空洞 bin，对数缩放后会放大成梳齿状毛刺。
    在显示层做一次高斯平滑，把空洞填平，得到连续的曲线。
    支持 (…, 256) 任意前置维度的数组（如 (3, 256) 或 (256,)）。
    """
    arr = np.asarray(hist, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        return arr.copy()
    if sigma <= 0:
        return arr.copy()
    radius = max(1, int(sigma * 3))
    xs = np.arange(-radius, radius + 1)
    kernel = np.exp(-(xs ** 2) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    flat = arr.reshape(-1, arr.shape[-1])
    out = np.empty_like(flat, dtype=np.float64)
    for i in range(flat.shape[0]):
        padded = np.pad(flat[i], radius, mode="edge")
        out[i] = np.convolve(padded, kernel, mode="valid")
    out = out.reshape(arr.shape)
    return out
