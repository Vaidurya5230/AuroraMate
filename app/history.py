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

ADJUST_UNITS = {
    "亮度": "", "对比度": "%", "饱和度": "%", "色温": "", "锐化": "",
    "阴影": "%", "中间调": "%", "高光": "%",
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
