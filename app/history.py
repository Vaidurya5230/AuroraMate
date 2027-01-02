"""非破坏式编辑的历史栈数据结构、步数上限与描述格式化。

从 main_window.py 拆出，方便单独理解与测试；主窗口仍保留 _history / _history_index
属性，行为完全不变。
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.adjust import temperature_kelvin_delta

# 历史步数上限：每步都持有 (全分辨率, 预览, 快速) 三张图像引用与蒙版副本，
# AI 消除/扩图/裁剪会不断产生新底图，不设上限会让内存随编辑次数线性增长。
MAX_HISTORY_STEPS = 40

# 历史总内存上限（字节）：40 步全分辨率大图（如 6000×4000 RGB 约 72 MB/张）
# 在连续 AI 操作产生多张新底图时仍可能占几 GB，超出预算时同样淘汰最早步骤。
# 共享同一图像对象的步骤（普通参数调整）只计一次。
MAX_HISTORY_BYTES = 512 * 1024 * 1024

ADJUST_UNITS = {
    "亮度": "", "对比度": "%", "饱和度": "%", "色温": "", "锐化": "",
    "黑色": "%", "阴影": "%", "中间调": "%", "高光": "%", "白色": "%",
}


@dataclass
class HistoryStep:
    """一步历史：全局状态 + 局部调整参数组 + 蒙版副本 + 图像引用 + 描述。

    image_ref 指向该步骤对应的 (full, preview, fast) 三图组，
    普通步骤共享同一引用，裁剪步骤指向新图组——撤销/跳转时能恢复正确图像。
    """

    state: tuple
    local: tuple  # (亮度, 对比度, 饱和度, 色温, 锐化)，与 ADJUSTMENTS 顺序一致
    mask: object  # numpy 数组副本或 None
    label: str
    image_ref: object = None  # (full, preview, fast) 元组，共享引用
    filter: object = None  # (LUT 名, 强度 0~100) 或 None
    raw: object = None  # engine.raw.RawParams 副本，RAW 参数变更时可撤销
    hsl: object = None  # 24 个整数，HSL 八色调整；None 兼容旧历史
    wb: object = None  # (R, G, B) 一键白平衡增益或 None
    effects: object = None  # 六项效果参数；None 兼容旧历史
    extra: object = None  # 曲线/色阶/清晰度/去雾/自动色调；None 兼容旧历史
    masks: object = None  # 多蒙版层快照 [app.mask_layers.MaskLayer]；None 兼容旧历史
    active_mask: int = -1  # 当时选中的蒙版层下标
    pristine_ref: object = None  # 最原始图像 (full, preview, fast) 元组，供原图对比使用


def describe_change_delta(name, before, after, prefix="") -> str:
    """把一次参数变化写成历史描述，例如「色温 +650 K」「饱和度 -10%」。"""
    if before == after:
        return ""
    if name == "色温":
        return f"{prefix}色温 {temperature_kelvin_delta(before, after):+d} K"
    delta = after - before
    return f"{prefix}{name} {delta:+d}{ADJUST_UNITS.get(name, '')}"


def trim_history(history: list, index: int, limit: int = MAX_HISTORY_STEPS):
    """把历史控制在 limit 步以内，淘汰最早步骤的图像/蒙版引用以释放内存。

    优先淘汰已撤销的头部步骤；若用户正停在很早的步骤，则改为淘汰
    最远的 redo 尾部，绝不丢掉当前步骤及其相邻的可撤销范围。
    返回 (新列表, 新索引, 是否发生删减)。
    """
    excess = len(history) - limit
    if excess <= 0:
        return history, index, False
    trimmed = False
    drop_head = min(excess, index)
    if drop_head > 0:
        del history[:drop_head]
        index -= drop_head
        excess -= drop_head
        trimmed = True
    if excess > 0:
        del history[len(history) - excess:]
        index = min(index, len(history) - 1)
        trimmed = True
    return history, index, trimmed


def _image_nbytes(image) -> int:
    """估算一张 PIL 图像占用内存（宽 × 高 × 通道数）。"""
    try:
        w, h = image.size
        mode = getattr(image, "mode", "RGB") or "RGB"
        channels = {"L": 1, "RGB": 3, "RGBA": 4, "CMYK": 4}.get(mode, 3)
        return int(w) * int(h) * channels
    except Exception:
        return 0


def estimate_history_bytes(steps) -> int:
    """估算一组历史步骤持有的总内存：共享的图像对象只计一次。"""
    seen_images = set()
    seen_masks = set()
    total = 0
    for step in steps:
        for ref_attr in ("image_ref", "pristine_ref"):
            ref = getattr(step, ref_attr, None)
            if not ref:
                continue
            for image in ref:
                if image is None:
                    continue
                key = id(image)
                if key in seen_images:
                    continue
                seen_images.add(key)
                total += _image_nbytes(image)
        mask = getattr(step, "mask", None)
        if mask is not None:
            key = id(mask)
            if key not in seen_masks:
                seen_masks.add(key)
                try:
                    total += int(mask.nbytes)
                except Exception:
                    pass
        for layer in getattr(step, "masks", None) or ():
            layer_mask = getattr(layer, "mask", None)
            if layer_mask is None:
                continue
            key = id(layer_mask)
            if key in seen_masks:
                continue
            seen_masks.add(key)
            try:
                total += int(layer_mask.nbytes)
            except Exception:
                pass
    return total


def trim_history_by_memory(history: list, index: int,
                           max_bytes: int = MAX_HISTORY_BYTES):
    """按总内存预算裁剪历史：淘汰最早步骤的图像/蒙版引用以释放内存。

    与 trim_history 相同的保留策略：优先淘汰当前步骤之前的旧步骤；
    当前步骤已是最早一步时淘汰最远的 redo 尾部；至少保留当前这一步。
    返回 (新列表, 新索引, 是否发生删减)，列表就地修改。
    """
    trimmed = False
    while len(history) > 1 and estimate_history_bytes(history) > max_bytes:
        if index > 0:
            del history[0]
            index -= 1
        else:
            del history[-1]
        trimmed = True
    return history, index, trimmed
