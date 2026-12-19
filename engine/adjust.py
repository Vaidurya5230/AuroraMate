"""像素调整模块（engine 层）。

这里放所有"改颜色/亮度"的运算。每个函数都接收一张图，
返回一张新图，绝不修改传入的原图——这就是非破坏性编辑。
"""

import numpy as np
from PIL import Image, ImageFilter

from .image_io import to_bytes


def _as_float_array(image: Image.Image) -> np.ndarray:
    """把图像转成形状为 (高, 宽, 3) 的浮点数组，方便做运算。"""
    w, h = image.size
    return np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)


def _from_float_array(arr: np.ndarray, size) -> Image.Image:
    """把浮点数组截断到 0~255 再转回图像。"""
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", size, clipped.tobytes())


def adjust_brightness(image: Image.Image, amount: int) -> Image.Image:
    """调整亮度。amount 范围 -255 ~ 255，负数变暗，正数变亮。

    原理：把整张图的每个像素值都加上 amount。
    像素是 0~255 的，加完可能超出范围，用 clip 截断到 0~255。
    """
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.int16)
    shifted = np.clip(arr + amount, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", image.size, shifted.tobytes())


def adjust_contrast(image: Image.Image, amount: int) -> Image.Image:
    """调整对比度。amount 范围 -100 ~ 100，0 表示不变。

    原理：以中灰 128 为中心，把每个像素与 128 的差距放大或缩小。
    factor = 1 + amount/100；amount>0 差距变大（更鲜明），<0 变小（更灰）。
    """
    factor = 1.0 + amount / 100.0
    arr = _as_float_array(image)
    out = (arr - 128.0) * factor + 128.0
    return _from_float_array(out, image.size)


def adjust_saturation(image: Image.Image, amount: int) -> Image.Image:
    """调整饱和度。amount 范围 -100 ~ 100，0 表示不变。

    原理：算出每个像素的灰度值，然后在“灰度”和“原色”之间插值。
    factor = 1 + amount/100；amount=-100 变黑白，正数更鲜艳。
    """
    factor = 1.0 + amount / 100.0
    arr = _as_float_array(image)
    # 人眼对绿最敏感、蓝最不敏感，用这组权重算灰度
    gray = (arr[:, :, 0] * 0.299 + arr[:, :, 1] * 0.587 + arr[:, :, 2] * 0.114)
    gray = gray[:, :, np.newaxis]  # 补一个维度，方便和 RGB 三个通道做运算
    out = gray + (arr - gray) * factor
    return _from_float_array(out, image.size)


def adjust_tones(image: Image.Image, shadows: int, midtones: int, highlights: int) -> Image.Image:
    """分区调整明暗。三个参数范围都是 -100~100，0 表示不变。

    原理：定义一条亮度映射曲线，在输入 64/128/192 三处分别上抬或下压，
    两端 0 和 255 固定（保住纯黑纯白）。对每个像素的每个颜色通道套用这条曲线。
    """
    xs = np.array([0, 64, 128, 192, 255], dtype=np.float32)
    ys = np.array(
        [0, 64 + shadows, 128 + midtones, 192 + highlights, 255],
        dtype=np.float32,
    )
    ys = np.clip(ys, 0, 255)
    # 保证曲线单调，避免控制点交叉导致映射错乱
    ys = np.maximum.accumulate(ys)

    arr = _as_float_array(image)
    out = np.interp(arr, xs, ys)
    return _from_float_array(out, image.size)


def adjust_temperature(image: Image.Image, amount: int) -> Image.Image:
    """调整色温。amount 范围 -100 ~ 100，0 表示不变。

    正数偏暖（黄橙）：提升红、压低蓝；负数偏冷（蓝）：压低红、提升蓝。
    做法是对 R 和 B 通道分别乘一个系数，G 通道不动。
    """
    factor = amount / 100.0
    arr = _as_float_array(image)
    out = arr.copy()
    out[:, :, 0] = arr[:, :, 0] * (1.0 + factor)  # 红
    out[:, :, 2] = arr[:, :, 2] * (1.0 - factor)  # 蓝
    return _from_float_array(out, image.size)


def adjust_sharpness(image: Image.Image, amount: int) -> Image.Image:
    """调整锐化。amount 范围 -100 ~ 100，0 表示不变。

    正值：先做模糊图，“原图 - 模糊图”就是细节，把细节加回原图变锐利。
    负值：在原图和模糊图之间插值，越负越柔和（模糊）。
    借助 PIL 的高斯模糊，避免额外安装依赖。
    """
    if amount == 0:
        return image.copy()
    blurred = image.filter(ImageFilter.GaussianBlur(radius=1.2))
    orig = _as_float_array(image)
    blur_arr = _as_float_array(blurred)
    if amount > 0:
        # 正值：细节增强，+100 时把细节强度加倍
        detail = orig - blur_arr
        out = orig + detail * (amount / 100.0)
    else:
        # 负值：往模糊图方向插值，-100 就是完全模糊
        t = -amount / 100.0
        out = orig * (1.0 - t) + blur_arr * t
    return _from_float_array(out, image.size)
