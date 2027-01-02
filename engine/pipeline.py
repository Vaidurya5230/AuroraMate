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
        "extra":   曲线 / 色阶 / 清晰度 / 去雾 / 自动色调 / 镜头校正 / 透视校正 / 镜头模糊（见 engine.extra）,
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
from .depth import estimate_depth
from .extra import normalize_extra
from .grain import apply_grain_to_image
from .hsl import adjust_hsl
from .lens_blur import apply_lens_blur
from .lens import apply_lens_correction
from .lut import apply_lut_to_image
from .mask import apply_mask
from .tone_lut import apply_tone_lut, combined_tone_lut
from .upright import apply_upright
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


def apply_local_layers(result, mask_layers, radius_scale=1.0):
    """依次把多个蒙版层的局部调整混合回画面。

    mask_layers: [(mask_array, local_params), ...]，按顺序叠加。
    每层都基于当前结果再调一次局部，然后只把该层蒙版区域替换进去，
    所以多个蒙版可以各自独立地调不同区域。
    radius_scale: 局部区域按比例缩小时同步缩放锐化半径。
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
                if func is adjust_sharpness and radius_scale != 1.0:
                    locally_adjusted = func(locally_adjusted, int(value),
                                            radius_scale=radius_scale)
                else:
                    locally_adjusted = func(locally_adjusted, int(value))
        result = apply_mask(result, locally_adjusted, layer_mask)
    return result


def apply_geometry(base, params):
    """只做与调色无关的几何预处理：镜头校正（畸变/暗角）+ Upright 透视。

    预览时这两个步骤的结果可以按底图缓存，调色参数变化时不必重复计算。
    """
    extra = normalize_extra((params or {}).get("extra"))
    result = base
    if extra["lens"] is not None:
        result = apply_lens_correction(result, extra["lens"])
    if extra["upright"] is not None:
        result = apply_upright(result, extra["upright"])
    return result


def has_geometry(params) -> bool:
    """当前参数里是否需要做镜头校正或 Upright 透视。"""
    extra = normalize_extra((params or {}).get("extra"))
    return extra["lens"] is not None or extra["upright"] is not None


def strip_geometry(params):
    """返回一份去掉了镜头校正/Upright 的参数副本（几何已提前应用到 base 上）。"""
    params = dict(params or {})
    if not has_geometry(params):
        return params
    extra = normalize_extra(params.get("extra"))
    extra["lens"] = None
    extra["upright"] = None
    params["extra"] = extra
    return params


def apply_pipeline(base, params, lut=None, mask=None, mask_layers=None, depth=None,
                   context=None):
    """把一套参数应用到图像上，返回新图像。

    mask: 单个蒙版数组（配合 params["local"]），需与 base 尺寸一致。
    mask_layers: [(mask_array, local_params), ...] 多蒙版层；传入时忽略
        mask 与 params["local"]，按层依次混合。
    depth: 景深图（float32 0~1，1 = 近），供镜头模糊使用；None 时在需要时
        用 engine.depth 现场估算（预览界面会提前在后台算好再传入）。
    context: 局部区域（ROI）渲染时的全图上下文
        {"offset": (x, y), "full_size": (宽, 高)}；清晰度、暗角、颗粒按整图
        尺寸/偏移计算，保证全分辨率局部渲染与整图渲染观感一致。
    """
    params = params or {}
    extra = normalize_extra(params.get("extra"))
    ctx_offset = None
    ctx_full_size = None
    if context:
        ctx_offset = context.get("offset")
        ctx_full_size = context.get("full_size")
    ctx_scale = 1.0
    if context:
        try:
            ctx_scale = max(0.01, float(context.get("scale", 1.0)))
        except (TypeError, ValueError):
            ctx_scale = 1.0

    # 镜头校正与 Upright 透视校正最先做：先把畸变/暗角/透视修回来，再做白平衡和调色
    result = apply_geometry(base, params)

    # 白平衡先做：在偏色被纠正后的画面上再调色，结果更符合直觉
    gains = params.get("wb_gains")
    result = apply_white_balance(result, gains) if gains is not None else result

    # 基础调色之前：自动色调、去雾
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
        result = adjust_sharpness(result, int(adjust[4]), radius_scale=ctx_scale)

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
        result = apply_clarity(
            result, extra["clarity"],
            max_edge=max(ctx_full_size) if ctx_full_size else None,
        )
    tone_lut = combined_tone_lut(extra["levels"], extra["curves"])
    if tone_lut is not None:
        result = apply_tone_lut(result, tone_lut)

    # 滤镜：在全局调整之后、局部蒙版之前套用
    filt = params.get("filter")
    strength = int(filt[1]) if filt else 0
    if lut is not None and strength > 0:
        result = apply_lut_to_image(result, lut, strength / 100.0)

    # 景深镜头模糊：在调色/LUT 之后、暗角与颗粒之前（让暗角、颗粒落在虚化后的画面上）
    # 局部区域渲染不做镜头模糊（景深/模糊半径依赖整图，统一回退到预览图）
    if extra["lens_blur"] is not None and context is None:
        blur_depth = depth
        if blur_depth is None:
            blur_depth, _source = estimate_depth(result)
        result = apply_lens_blur(result, extra["lens_blur"], blur_depth)

    # 效果：暗角 → 颗粒，放在 LUT 之后、局部蒙版之前
    effects = list(params.get("effects") or DEFAULT_EFFECTS)
    effects += list(DEFAULT_EFFECTS[len(effects):])
    if effects[0] > 0:
        result = apply_vignette_to_image(
            result, effects[0], effects[1], effects[2],
            full_size=ctx_full_size, offset=ctx_offset,
        )
    if effects[3] > 0:
        result = apply_grain_to_image(
            result, effects[3], effects[4], effects[5],
            offset=ctx_offset, scale=ctx_scale,
        )

    if mask_layers:
        result = apply_local_layers(result, mask_layers, radius_scale=ctx_scale)
    else:
        local = list(params.get("local") or ZERO_LOCAL)
        local += [0] * (5 - len(local))
        if mask is not None and any(local[:5]):
            result = apply_local_layers(result, [(mask, local)],
                                        radius_scale=ctx_scale)
    return result
