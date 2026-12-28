"""扩展调整参数的统一结构与归一化（曲线/色阶/清晰度/去雾/自动色调）。

用纯字典表示，方便同时进历史步骤、调色配方和 JSON 文件；老版本没有该字段时
一律按 DEFAULT_EXTRA 处理，保证向后兼容。
"""

from __future__ import annotations

CHANNELS = ("master", "red", "green", "blue")
IDENTITY_CURVE = [[0.0, 0.0], [1.0, 1.0]]
# levels: [输入黑场, 输入白场, 伽马(100=1.0), 输出黑场, 输出白场]
DEFAULT_LEVELS = [0, 255, 100, 0, 255]
LEVEL_LIMITS = ((0, 240), (15, 255), (30, 300), (0, 255), (0, 255))
DEFAULT_EXTRA = {
    "curves": None,       # None 或 {channel: [[x, y], ...]}
    "levels": None,       # None 或 5 个整数
    "clarity": 0,         # 0~100
    "dehaze": 0,          # 0~100
    "auto_tone": None,    # None 或 [black, white, gamma_ui, gain_r, gain_g, gain_b]
}


def _clamp(value, low, high, default):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def normalize_curve_points(points) -> list:
    """把控制点整理成按 x 排序、端点固定在 (0,0)/(1,1) 的列表。"""
    cleaned = []
    if isinstance(points, (list, tuple)):
        for item in points:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            x = _clamp(item[0], 0.0, 1.0, 0.0)
            y = _clamp(item[1], 0.0, 1.0, x)
            cleaned.append([round(x, 4), round(y, 4)])
    cleaned = [p for p in cleaned if 0.001 < p[0] < 0.999]
    cleaned.sort(key=lambda p: p[0])
    # 相邻太近的点合并，避免插值出现台阶
    unique = []
    for p in cleaned:
        if unique and p[0] - unique[-1][0] < 0.01:
            unique[-1] = p
        else:
            unique.append(p)
    return [[0.0, 0.0]] + unique + [[1.0, 1.0]]


def normalize_curves(value) -> dict | None:
    """整理四通道曲线；全为恒等曲线时返回 None（快速跳过）。"""
    if not isinstance(value, dict):
        return None
    result = {}
    for ch in CHANNELS:
        points = normalize_curve_points(value.get(ch))
        if len(points) > 2:
            result[ch] = points
    return result or None


def normalize_levels(value) -> list | None:
    """整理色阶五参数；全为默认值时返回 None（快速跳过）。"""
    if not isinstance(value, (list, tuple)) or len(value) != 5:
        return None
    out = []
    for i, item in enumerate(value):
        low, high = LEVEL_LIMITS[i]
        try:
            n = int(round(float(item)))
        except (TypeError, ValueError):
            n = DEFAULT_LEVELS[i]
        out.append(max(low, min(high, n)))
    if out[1] - out[0] < 15:
        out[1] = min(255, out[0] + 15)
    return None if out == DEFAULT_LEVELS else out


def normalize_auto_tone(value) -> list | None:
    """整理自动色调参数：黑场/白场/伽马 + 已归一到 G=1 的 RGB 增益。"""
    if not isinstance(value, (list, tuple)) or len(value) != 6:
        return None
    black = int(_clamp(value[0], 0, 200, 0))
    white = int(_clamp(value[1], black + 20, 255, 255))
    gamma = int(_clamp(value[2], 30, 300, 100))
    gains = []
    for i in range(3, 6):
        g = _clamp(value[i], 0.5, 2.0, 1.0)
        gains.append(0.0 if g != g else g)
    if gains[1] < 1e-4:
        gains[1] = 1.0
    gains = [round(max(0.5, min(2.0, g / gains[1])), 4) for g in gains]
    return [black, white, gamma] + gains


def normalize_extra(value) -> dict:
    """把任意字典补全为合法的扩展参数；坏值按默认处理。"""
    data = value if isinstance(value, dict) else {}
    return {
        "curves": normalize_curves(data.get("curves")),
        "levels": normalize_levels(data.get("levels")),
        "clarity": int(_clamp(data.get("clarity", 0), 0, 100, 0)),
        "dehaze": int(_clamp(data.get("dehaze", 0), 0, 100, 0)),
        "auto_tone": normalize_auto_tone(data.get("auto_tone")),
    }


def is_identity_extra(extra) -> bool:
    """是否全部为中性值，供渲染链快速跳过。"""
    e = normalize_extra(extra)
    return (e["curves"] is None and e["levels"] is None
            and e["clarity"] == 0 and e["dehaze"] == 0
            and e["auto_tone"] is None)


def describe_extra(old, new) -> str:
    """生成历史步骤里的中文增量描述，例如「清晰度 +20%」「去雾 +30%」「曲线已调整」。"""
    a, b = normalize_extra(old), normalize_extra(new)
    parts = []
    if a["clarity"] != b["clarity"]:
        parts.append(f"清晰度 {b['clarity'] - a['clarity']:+d}%")
    if a["dehaze"] != b["dehaze"]:
        parts.append(f"去雾 {b['dehaze'] - a['dehaze']:+d}%")
    if a["levels"] != b["levels"]:
        parts.append("色阶已调整" if b["levels"] is not None else "色阶已重置")
    if a["curves"] != b["curves"]:
        parts.append("曲线已调整" if b["curves"] is not None else "曲线已重置")
    if a["auto_tone"] != b["auto_tone"]:
        parts.append("自动色调" if b["auto_tone"] is not None else "清除自动色调")
    return "，".join(parts)
