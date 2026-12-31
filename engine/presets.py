"""调色配方（engine 层）。

把一套调整参数存成一个小小的 JSON 文件，方便复用、备份和批量套用。
这一层不认识 Qt、也不认识 PIL，只处理字典和文件，所以可以独立测试。

配方包含：
- adjust: 全局五项（亮度/对比度/饱和度/色温/锐化）
- tones:  五段影调（黑色/阴影/中间调/高光/白色），旧文件里的 3 段会自动迁移
- hsl:    HSL 八色 × 三项（色相/饱和度/明亮度），共 24 个整数
- wb_gains: 一键白平衡增益 (R, G, B)，G 以 1 为基准，或 None
- local:  局部五项（与全局同顺序）
- filter: (LUT 名字, 强度) 或 None
- effects: 暗角强度/范围/柔和度 + 颗粒强度/大小/色彩程度，共 6 个整数
- extra:  曲线/色阶/清晰度/去雾/自动色调参数字典（见 engine.extra）
- raw:    RAW 解码参数字典或 None

刻意不存蒙版：蒙版和具体照片绑定，套到别的图上没有意义。
"""

import json
import os
import re
from pathlib import Path

from .extra import normalize_extra

FORMAT = "auroramate-preset"
VERSION = 1

# 每项的合法范围，顺序与 engine.adjust / main_window.ADJUSTMENTS 一致
ADJUST_LIMITS = ((-255, 255), (-100, 100), (-100, 100), (-100, 100), (-100, 100))
TONE_LIMITS = ((-100, 100),) * 5
HSL_LIMITS = ((-100, 100),) * 24
GAIN_LIMITS = (0.5, 2.0)
WB_MODES = ("as_shot", "daylight", "cloudy", "tungsten", "auto")
DEMOSAIC_MODES = ("ahd", "dcb", "amaze", "vcd", "ppg", "linear")
# 效果页六项：暗角(强度/范围/柔和度) + 颗粒(强度/大小/色彩程度)
EFFECT_LIMITS = ((0, 100), (0, 100), (0, 100), (0, 100), (1, 4), (0, 100))
EFFECT_DEFAULTS = (0, 50, 50, 0, 2, 0)


def default_presets_dir() -> str:
    """返回用户文档下的配方目录（与 LUT 目录同一个父级）。"""
    return str(Path.home() / "Documents" / "AuroraMate" / "Presets")


def safe_filename(name: str) -> str:
    """把配方名变成安全的 Windows 文件名，去掉路径分隔符等非法字符。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip()
    return cleaned[:80] or "未命名配方"


def _as_int_list(value, count, limits, default=0):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        return [default] * count
    out = []
    for i, item in enumerate(value):
        try:
            number = int(item)
        except (TypeError, ValueError):
            number = default
        low, high = limits[i]
        out.append(max(low, min(high, number)))
    return out


def _normalize_filter(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    name = value[0]
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        strength = int(value[1])
    except (TypeError, ValueError):
        strength = 10
    return [name.strip(), max(0, min(100, strength))]


def _normalize_wb_gains(value):
    """一键白平衡增益：三个数、以 G 为 1，坏数据按 None 处理。"""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    numbers = []
    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        if number != number:  # NaN
            return None
        numbers.append(number)
    if numbers[1] <= 1e-6:
        return None
    return [round(max(GAIN_LIMITS[0], min(GAIN_LIMITS[1], v / numbers[1])), 4)
            for v in numbers]


def _normalize_effects(value):
    """效果参数：缺字段用默认值，坏数据按位置回退，越界截断。"""
    if not isinstance(value, (list, tuple)) or len(value) != len(EFFECT_DEFAULTS):
        return list(EFFECT_DEFAULTS)
    out = []
    for i, item in enumerate(value):
        try:
            number = int(item)
        except (TypeError, ValueError):
            number = EFFECT_DEFAULTS[i]
        low, high = EFFECT_LIMITS[i]
        out.append(max(low, min(high, number)))
    return out


def _normalize_raw(value):
    if not isinstance(value, dict):
        return None
    wb = value.get("white_balance", "as_shot")
    if wb not in WB_MODES:
        wb = "as_shot"
    demosaic = value.get("demosaic", "ahd")
    if demosaic not in DEMOSAIC_MODES:
        demosaic = "ahd"

    def number(key, default, low, high):
        try:
            v = float(value.get(key, default))
        except (TypeError, ValueError):
            v = default
        return round(max(low, min(high, v)), 4)

    return {
        "white_balance": wb,
        "exposure": number("exposure", 0.0, -3.0, 3.0),
        "highlight_recover": number("highlight_recover", 0.0, 0.0, 1.0),
        "tone_strength": number("tone_strength", 1.0, 0.0, 1.0),
        "demosaic": demosaic,
    }


def _normalize_tones(value):
    """五段影调；兼容只有 3 项的旧配方（阴影/中间调/高光 → 居中三项）。"""
    if not isinstance(value, (list, tuple)):
        return [0] * 5
    if len(value) == 3:
        tones = [0] + list(value) + [0]
    elif len(value) == 5:
        tones = list(value)
    else:
        return [0] * 5
    return _as_int_list(tones, 5, TONE_LIMITS)


def normalize_payload(data: dict) -> dict:
    """把任意字典补成完整配方。缺字段用默认值，越界值截断。

    这样老版本配方、手写的配方、甚至缺字段的 JSON 都能安全加载。
    """
    if not isinstance(data, dict):
        raise ValueError("配方内容必须是一个 JSON 对象")
    name = str(data.get("name") or "未命名配方").strip() or "未命名配方"
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": name,
        "adjust": _as_int_list(data.get("adjust"), 5, ADJUST_LIMITS),
        "tones": _normalize_tones(data.get("tones")),
        "hsl": _as_int_list(data.get("hsl"), 24, HSL_LIMITS),
        "wb_gains": _normalize_wb_gains(data.get("wb_gains")),
        "local": _as_int_list(data.get("local"), 5, ADJUST_LIMITS),
        "filter": _normalize_filter(data.get("filter")),
        "effects": _normalize_effects(data.get("effects")),
        "extra": normalize_extra(data.get("extra")),
        "raw": _normalize_raw(data.get("raw")),
    }


def make_preset(name, adjust, tones, local, filter_value=None, raw=None,
                hsl=None, wb_gains=None, effects=None, extra=None) -> dict:
    """构造一份配方。raw 传 RawParams 实例或字典都行。"""
    raw_dict = None
    if raw is not None:
        if isinstance(raw, dict):
            raw_dict = dict(raw)
        else:
            raw_dict = {
                "white_balance": getattr(raw, "white_balance", "as_shot"),
                "exposure": getattr(raw, "exposure", 0.0),
                "highlight_recover": getattr(raw, "highlight_recover", 0.0),
                "tone_strength": getattr(raw, "tone_strength", 1.0),
                "demosaic": getattr(raw, "demosaic", "ahd"),
            }
    return normalize_payload({
        "name": name,
        "adjust": adjust,
        "tones": tones,
        "hsl": hsl,
        "wb_gains": wb_gains,
        "local": local,
        "filter": filter_value,
        "effects": effects,
        "extra": extra,
        "raw": raw_dict,
    })


def export_preset(preset: dict, path: str) -> str:
    """把配方写到任意指定路径（导出 JSON 用），返回该路径。"""
    payload = normalize_payload(preset)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def save_preset(preset: dict, directory: str = None) -> str:
    """写入配方文件，返回完整路径。同名会覆盖。"""
    payload = normalize_payload(preset)
    directory = directory or default_presets_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, safe_filename(payload["name"]) + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def load_preset(path: str) -> dict:
    """读取配方文件；文件损坏或格式不对时抛 ValueError。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"无法读取配方：{e}") from e
    return normalize_payload(data)


def list_presets(directory: str = None) -> list:
    """列出目录里的所有配方，返回 [(名字, 路径)]，按名字排序。

    坏文件直接跳过——不要让一个损坏的 JSON 让整个下拉框失效。
    """
    directory = directory or default_presets_dir()
    if not os.path.isdir(directory):
        return []
    result = []
    for filename in os.listdir(directory):
        if not filename.lower().endswith(".json"):
            continue
        path = os.path.join(directory, filename)
        try:
            result.append((load_preset(path)["name"], path))
        except ValueError:
            continue
    return sorted(result, key=lambda item: item[0].lower())


def delete_preset(name_or_path: str, directory: str = None) -> bool:
    """按名字或完整路径删除配方，成功返回 True。"""
    if os.path.isfile(name_or_path):
        path = name_or_path
    else:
        directory = directory or default_presets_dir()
        path = os.path.join(directory, safe_filename(name_or_path) + ".json")
    try:
        os.remove(path)
        return True
    except OSError:
        return False
