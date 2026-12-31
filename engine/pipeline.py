"""纯函数渲染管线（不依赖 Qt）。

主窗口的预览/导出与批量导出的后台线程共用这一份实现，
参数全部通过字典传入，避免在后台线程读取界面控件：

    {
        "adjust":  [brightness, contrast, saturation, temperature, sharpness],
        "tones":   [blacks, shadows, midtones, highlights, whites],
        "hsl":     [24 个整数],
        "wb_gains": [r, g, b] 或 None,
        "local":   [brightness, contrast, saturation, temperature, sharpness],
        "filter":  (LUT 名字, 强度) 或 None   # LUT 数组由调用方通过 lut 传入
        "effects": [暗角强度, 范围, 柔和度, 颗粒强度, 大小, 色彩程度],
        "extra":   曲线 / 色阶 / 清晰度 / 去雾 / 自动色调（见 engine.extra）,
    }
"""

from __future__ import annotations

from .adjust import (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
    adjust_sharpness,
    adjust_temperature,
    adjust_tones,
)
from .auto_tone import apply_auto_tone
from .clarity import apply_clarity
from .dehaze import apply_dehaze
from .extra import normalize_extra
from .grain import apply_grain_to_image
from .hsl import adjust_hsl
from .lut import apply_lut_to_image
from .mask import apply_mask
from .tone_lut import apply_tone_lut, combined_tone_lut
from .vignette import apply_vignette_to_image
from .white_balance import apply_white_balance

DEFAULT_EFFECTS = (0, 50, 50, 0, 2, 0)
ZERO_LOCAL = (0, 0, 0, 0, 0)
ZERO_HSL = (0,) * 24
LOCAL_FUNCS = (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
    adjust_temperature,
    adjust_sharpness,
)


def apply_local_layers(result, mask_layers):
    """依次把多个蒙版层的局部调整混合回画面。

    mask_layers: [(mask_array, local_params), ...]，按顺序叠加。
    每层都基于当前结果再调一次局部，然后只把该层蒙版区域替换进去，
    所以多个蒙版可以各自独立地调不同区域。
    """
    for layer_mask, layer_local in mask_layers or ():
        if layer_mask is None:
            continue
        local = list(layer_local or ZERO_LOCAL)
        local += [0] * (5 - len(local))
        if not any(int(v) for v in local[:5]):
            continue
        locally_adjusted = result
        for func, value in zip(LOCAL_FUNCS, local[:5]):
            if value:
                locally_adjusted = func(locally_adjusted, int(value))
        result = apply_mask(result, locally_adjusted, layer_mask)
    return result


def apply_pipeline(base, params, lut=None, mask=None, mask_layers=None):
    """把一套参数应用到图像上，返回新图像。

    mask: 单个蒙版数组（配合 params["local"]），需与 base 尺寸一致。
    mask_layers: [(mask_array, local_params), ...] 多蒙版层；传入时忽略
        mask 与 params["local"]，按层依次混合。
    """
    params = params or {}

    # 白平衡先做：在偏色被纠正后的画面上再调色，结果更符合直觉
    gains = params.get("wb_gains")
    result = apply_white_balance(base, gains) if gains is not None else base

    # 基础调色之前：自动色调、去雾
    extra = normalize_extra(params.get("extra"))
    if extra["auto_tone"] is not None:
        result = apply_auto_tone(result, extra["auto_tone"])
    if extra["dehaze"] > 0:
        result = apply_dehaze(result, extra["dehaze"])

    adjust = list(params.get("adjust") or (0, 0, 0, 0, 0))
    adjust += [0] * (5 - len(adjust))
    # 零值直接跳过，避免无意义的 uint8 → float32 → uint8 往返拷贝
    if adjust[0]:
        result = adjust_brightness(result, int(adjust[0]))
    if adjust[1]:
        result = adjust_contrast(result, int(adjust[1]))
    if adjust[2]:
        result = adjust_saturation(result, int(adjust[2]))
    if adjust[3]:
        result = adjust_temperature(result, int(adjust[3]))
    if adjust[4]:
        result = adjust_sharpness(result, int(adjust[4]))

    tones = list(params.get("tones") or (0, 0, 0, 0, 0))
    if len(tones) == 3:
        # 兼容旧配方/旧调用：3 段（阴影/中间调/高光）迁移到 5 段中间三项
        tones = [0, tones[0], tones[1], tones[2], 0]
    tones += [0] * (5 - len(tones))
    if any(int(v) for v in tones[:5]):
        result = adjust_tones(result, *[int(v) for v in tones[:5]])

    # HSL 在全局色调之后、胶片滤镜之前，避免滤镜把目标色相挪走
    hsl = tuple(params.get("hsl") or ZERO_HSL)
    if any(hsl):
        result = adjust_hsl(result, hsl)

    # HSL 之后、LUT 之前：清晰度、色阶、曲线
    # 色阶与曲线合并成一张 (3, 256) 查找表一次查完，避免逐层全图映射
    if extra["clarity"] > 0:
        result = apply_clarity(result, extra["clarity"])
    tone_lut = combined_tone_lut(extra["levels"], extra["curves"])
    if tone_lut is not None:
        result = apply_tone_lut(result, tone_lut)

    # 滤镜：在全局调整之后、局部蒙版之前套用
    filt = params.get("filter")
    strength = int(filt[1]) if filt else 0
    if lut is not None and strength > 0:
        result = apply_lut_to_image(result, lut, strength / 100.0)

    # 效果：暗角 → 颗粒，放在 LUT 之后、局部蒙版之前
    effects = list(params.get("effects") or DEFAULT_EFFECTS)
    effects += list(DEFAULT_EFFECTS[len(effects):])
    if effects[0] > 0:
        result = apply_vignette_to_image(result, effects[0], effects[1], effects[2])
    if effects[3] > 0:
        result = apply_grain_to_image(result, effects[3], effects[4], effects[5])

    if mask_layers:
        result = apply_local_layers(result, mask_layers)
    else:
        local = list(params.get("local") or ZERO_LOCAL)
        local += [0] * (5 - len(local))
        if mask is not None and any(local[:5]):
            result = apply_local_layers(result, [(mask, local)])
    return result
