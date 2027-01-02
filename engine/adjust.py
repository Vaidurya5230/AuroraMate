"""像素调整模块（engine 层）。

这里放所有"改颜色/亮度"的运算。每个函数都接收一张图，
返回一张新图，绝不修改传入的原图——这就是非破坏性编辑。
"""

import numpy as np
from PIL import Image, ImageFilter

from .image_io import to_bytes

# 色温滑杆是 -100~100 的相对量，界面上额外显示成更直观的 Kelvin。
# 0 对应日光中性 5500K；-100 是暖钨丝灯 2500K；+100 是冷蓝天 12000K。
TEMPERATURE_NEUTRAL_K = 5500
TEMPERATURE_MIN_K = 2500
TEMPERATURE_MAX_K = 12000


def temperature_to_kelvin(amount) -> int:
    """把色温滑杆值换算成 Kelvin（取整到 10K，方便界面显示）。"""
    try:
        value = float(amount)
    except (TypeError, ValueError):
        value = 0.0
    value = max(-100.0, min(100.0, value))
    if value <= 0:
        kelvin = TEMPERATURE_NEUTRAL_K + (TEMPERATURE_NEUTRAL_K - TEMPERATURE_MIN_K) * value / 100.0
    else:
        kelvin = TEMPERATURE_NEUTRAL_K + (TEMPERATURE_MAX_K - TEMPERATURE_NEUTRAL_K) * value / 100.0
    return int(round(kelvin / 10.0) * 10)


def temperature_kelvin_delta(old, new) -> int:
    """色温从 old 调到 new，变化了多少 K（带正负号的意义在调用方格式化）。"""
    return temperature_to_kelvin(new) - temperature_to_kelvin(old)


def _as_float_array(image: Image.Image) -> np.ndarray:
    """把图像转成形状为 (高, 宽, 3) 的浮点数组，方便做运算。"""
    w, h = image.size
    return np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)


def _from_float_array(arr: np.ndarray, size) -> Image.Image:
    """把浮点数组截断到 0~255 再转回图像。"""
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", size, clipped.tobytes())


# 色温最大单通道相对偏移：用 tanh 收尾，滑杆拉满也不会把某个通道压到 0
TEMPERATURE_MAX_SHIFT = 0.42
TEMPERATURE_SHAPE = 1.15


def adjust_brightness(image: Image.Image, amount: int) -> Image.Image:
    """调整亮度。amount 范围 -255 ~ 255，负数变暗，正数变亮。

    原理：把整张图的每个像素值都加上 amount。
    像素是 0~255 的，加完可能超出范围，用 clip 截断到 0~255。
    """
    if amount == 0:
        return image.copy()
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.int16)
    shifted = np.clip(arr + amount, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", image.size, shifted.tobytes())


def adjust_contrast(image: Image.Image, amount: int) -> Image.Image:
    """调整对比度。amount 范围 -100 ~ 100，0 表示不变。

    原理：以中灰 128 为中心，把每个像素与 128 的差距放大或缩小。
    factor = 1 + amount/100；amount>0 差距变大（更鲜明），<0 变小（更灰）。
    """
    factor = 1.0 + amount / 100.0
    if amount == 0:
        return image.copy()
    # 逐像素只依赖自身数值，256 项查找表一次映射即可（比 float 全图运算快得多）
    lut = np.clip((np.arange(256, dtype=np.float32) - 128.0) * factor + 128.0, 0, 255)
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8)
    return Image.frombytes("RGB", image.size, lut.astype(np.uint8)[arr].tobytes())


def adjust_saturation(image: Image.Image, amount: int) -> Image.Image:
    """调整饱和度。amount 范围 -100 ~ 100，0 表示不变。

    原理：算出每个像素的灰度值，然后在“灰度”和“原色”之间插值。
    factor = 1 + amount/100；amount=-100 变黑白，正数更鲜艳。
    """
    factor = max(0.0, 1.0 + amount / 100.0)
    if amount == 0:
        return image.copy()
    # 借助 Pillow 的 C 实现（与原公式逐像素结果一致，速度快约 4 倍）
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    from PIL import ImageEnhance

    return ImageEnhance.Color(rgb).enhance(factor)


# 五段影调：黑色 / 阴影 / 中间调 / 高光 / 白色
# 直方图横向等分为 5 段，各段中心作为控制点，两端 (0,0) 与 (255,255) 固定，
# 这样纯黑纯白始终保留，五个参数分别抬升/压低对应亮度范围（类似 Lightroom）。
_TONE_ZONE_CENTERS = (25.5, 76.5, 127.5, 178.5, 229.5)
_TONE_XS = np.array((0.0,) + _TONE_ZONE_CENTERS + (255.0,), dtype=np.float32)


def adjust_tones(image: Image.Image, blacks: int = 0, shadows: int = 0,
                 midtones: int = 0, highlights: int = 0, whites: int = 0) -> Image.Image:
    """五段影调调整。五个参数范围都是 -100~100，0 表示不变。

    原理：在亮度轴上取纯黑 0、五段中心（约 25/77/128/179/230）和纯白 255
    共 7 个控制点，把对应的 y 抬升或压低（纯黑纯白固定），
    保证曲线单调不交叉，再对 R/G/B 三个通道套用同一条映射曲线。
    """
    offsets = [blacks, shadows, midtones, highlights, whites]
    if not any(int(v) for v in offsets):
        return image.copy()
    ys = [0.0]
    for center, offset in zip(_TONE_ZONE_CENTERS, offsets):
        try:
            shift = float(offset)
        except (TypeError, ValueError):
            shift = 0.0
        shift = max(-100.0, min(100.0, shift))
        ys.append(center + shift)
    ys.append(255.0)
    ys = np.array(ys, dtype=np.float32)
    ys = np.clip(ys, 0, 255)
    # 保证曲线单调，避免控制点交叉导致映射错乱
    ys = np.maximum.accumulate(ys)

    # 同一条曲线作用于 RGB 三个通道：预生成 256 项查找表后一次查表
    lut = np.clip(np.interp(np.arange(256, dtype=np.float32), _TONE_XS, ys), 0, 255)
    lut = lut.astype(np.uint8)
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8)
    return Image.frombytes("RGB", image.size, lut[arr].tobytes())


def adjust_temperature(image: Image.Image, amount: int) -> Image.Image:
    """调整色温。amount 范围 -100 ~ 100，0 表示不变。

    正数偏暖（黄橙）：提升红、压低蓝；负数偏冷（蓝）：压低红、提升蓝。
    用 tanh 压缩偏移量，滑杆拉满时单通道也不会降到 0（不丢颜色信息），
    且正负方向对称：暖化红通道的增量等于冷化蓝通道的增量。
    """
    if amount == 0:
        return image.copy()
    factor = max(-1.0, min(1.0, float(amount) / 100.0))
    shift = TEMPERATURE_MAX_SHIFT * float(np.tanh(factor * TEMPERATURE_SHAPE))
    # 只改红、蓝通道增益：各生成 256 项查找表映射
    levels = np.arange(256, dtype=np.float32)
    red_lut = np.clip(levels * (1.0 + shift), 0, 255).astype(np.uint8)
    blue_lut = np.clip(levels * (1.0 - shift), 0, 255).astype(np.uint8)
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).reshape(-1, 3)
    out = arr.copy()
    out[:, 0] = red_lut[arr[:, 0]]
    out[:, 2] = blue_lut[arr[:, 2]]
    return Image.frombytes("RGB", image.size, out.tobytes())


def adjust_sharpness(image: Image.Image, amount: int, radius_scale: float = 1.0) -> Image.Image:
    """调整锐化。amount 范围 -100 ~ 100，0 表示不变。

    正值：先做模糊图，“原图 - 模糊图”就是细节，把细节加回原图变锐利。
    负值：在原图和模糊图之间插值，越负越柔和（模糊）。
    借助 PIL 的高斯模糊，避免额外安装依赖。
    radius_scale: 局部区域按比例缩小渲染时，同步缩放模糊半径，保持观感一致。
    """
    if amount == 0:
        return image.copy()
    radius = max(0.3, 1.2 * float(radius_scale or 1.0))
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    if amount > 0:
        # 正值：细节增强（C 实现的反锐化掩模，和原公式视觉一致且快一些）
        return rgb.filter(
            ImageFilter.UnsharpMask(radius=radius, percent=int(amount), threshold=0)
        )
    # 负值：往模糊图方向插值，-100 就是完全模糊
    t = min(1.0, -amount / 100.0)
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
    return Image.blend(rgb, blurred, t)
