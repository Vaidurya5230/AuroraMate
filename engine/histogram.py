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
