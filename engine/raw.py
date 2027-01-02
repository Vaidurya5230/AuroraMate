"""线性 RAW 处理引擎（engine 层）。

设计目标：把相机 RAW 文件按物理正确的方式转成 sRGB 图像，
走的是「16-bit 线性解码 → 曝光/白平衡 → ACES filmic tone mapping → sRGB gamma」链路，
与 spektrafilm 的内部管线思路一致，但实现完全独立（只依赖 numpy + rawpy）。

为什么不直接在 sRGB 上处理：RAW 传感器数据是线性的、动态范围远高于 8-bit。
先在 16-bit 线性空间做完曝光和白平衡，最后一次性 tone map 到显示空间，
高光细节和色彩过渡都会比「直接解码成 8-bit JPEG」好得多。

本模块不认识 Qt，只返回 PIL Image。
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

try:
    import rawpy
except ImportError:  # 没装 rawpy 时给出清晰提示，不影响其他功能
    rawpy = None


# 白平衡模式：names 用于界面显示，rawpy 参数在 decode 时解析
WB_MODES = ("as_shot", "daylight", "cloudy", "tungsten", "auto")
WB_LABELS = {
    "as_shot": "相机白平衡（推荐）",
    "daylight": "日光",
    "cloudy": "阴天",
    "tungsten": "钨丝灯",
    "auto": "自动",
}

# 去马赛克算法：rawpy 支持多种 Bayer 插值算法，细节与速度各有取舍
DEMOSAIC_MODES = ("ahd", "dcb", "amaze", "vcd", "ppg", "linear")
DEMOSAIC_LABELS = {
    "ahd": "AHD（默认·均衡）",
    "dcb": "DCB（细节更好·较慢）",
    "amaze": "AMaZE（高细节·较慢）",
    "vcd": "VCD（均衡）",
    "ppg": "PPG（快速）",
    "linear": "线性（最快·预览）",
}
_DEMOSAIC_ENUM = {
    "ahd": "AHD",
    "dcb": "DCB",
    "amaze": "AMAZE",
    "vcd": "VCD",
    "ppg": "PPG",
    "linear": "LINEAR",
}

# 常见光源的 RGB 增益（相对 daylight 的乘数，R/G/B），用于线性空间白平衡。
# 取自色温近似，足够实用；不做 colour-science 那套完整色适应，避免引入重依赖。
_WB_GAIN = {
    "daylight": (1.00, 1.00, 1.00),
    "cloudy": (1.18, 1.00, 0.92),
    "tungsten": (0.72, 0.92, 1.28),
}


@dataclass
class RawParams:
    """RAW 解码参数。改任意一个值都能重新解码出不同画面。"""

    white_balance: str = "as_shot"  # as_shot / daylight / cloudy / tungsten / auto
    exposure: float = 0.0           # 曝光补偿，单位 EV（-3 ~ +3）
    highlight_recover: float = 0.0  # 高光压缩（0~1），越高高光越柔和、越不容易死白
    tone_strength: float = 1.0      # ACES tone mapping 强度（0~1）
    demosaic: str = "ahd"           # 去马赛克算法：ahd / dcb / amaze / vcd / ppg / linear


class RawInfo:
    """打开 RAW 时读出的元数据，供界面显示。"""

    def __init__(self, camera: str, width: int, height: int, wb: tuple):
        self.camera = camera
        self.width = width
        self.height = height
        self.wb = wb  # 相机记录的白平衡增益 RGGB

    def __str__(self):
        return f"{self.camera} · {self.width}×{self.height}"


def is_raw(path: str) -> bool:
    """按扩展名判断是不是 RAW 文件。"""
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    return ext in {
        "dng", "nef", "nrw", "cr2", "cr3", "crw", "arw", "srf", "sr2",
        "raf", "rw2", "rwl", "orf", "pef", "ptx", "3fr", "fff", "iiq",
        "k25", "kdc", "mos", "mrw", "x3f", "cap", "data",
    }


_BRAND_BY_EXT = {
    "cr2": "佳能 Canon", "cr3": "佳能 Canon", "crw": "佳能 Canon",
    "nef": "尼康 Nikon", "nrw": "尼康 Nikon",
    "arw": "索尼 Sony", "srf": "索尼 Sony", "sr2": "索尼 Sony",
    "raf": "富士 Fujifilm", "rw2": "松下 Panasonic", "rwl": "松下 Panasonic",
    "orf": "奥林巴斯 Olympus", "pef": "宾得 Pentax", "ptx": "宾得 Pentax",
    "dng": "DNG", "3fr": "哈苏 Hasselblad", "iiq": "Phase One",
}


def probe(path: str) -> Optional[RawInfo]:
    """只读取 RAW 元数据，不做完整解码（用于打开前判断相机和尺寸）。"""
    if rawpy is None:
        raise RuntimeError("未安装 rawpy，无法读取 RAW 文件。")
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    brand = _BRAND_BY_EXT.get(ext, "RAW")
    with rawpy.imread(path) as raw:
        return RawInfo(
            camera=brand,
            width=raw.sizes.width,
            height=raw.sizes.height,
            wb=tuple(raw.camera_whitebalance),
        )


# ACES2065-1 (AP0, D60) → 线性 sRGB / Rec.709 (D65) 色域转换矩阵
# （含 Bradford 色适应）。rawpy 以 ACES 宽色域线性输出，若直接做 tone map
# + sRGB gamma，饱和度和色相会偏离标准 sRGB，因此先转到 sRGB 线性空间。
_AP0_TO_SRGB = np.array([
    [2.521686, -1.134130, -0.387300],
    [-0.276265, 1.372920, -0.096660],
    [-0.015872, -0.152780, 1.168650],
], dtype=np.float32)


def _ap0_to_srgb(linear: np.ndarray) -> np.ndarray:
    """把 ACES AP0 线性 RGB 转到线性 sRGB；负值（色域外）截到 0。"""
    return np.maximum(linear @ _AP0_TO_SRGB.T, 0.0)


def _aces_filmic(x: np.ndarray) -> np.ndarray:
    """ACES filmic tone mapping（Narkowicz 近似），输入线性 HDR，输出 0~1。"""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """线性光 → sRGB gamma 编码（IEC 61966-2-1 标准分段曲线）。"""
    lo = x <= 0.0031308
    out = np.empty_like(x)
    out[lo] = x[lo] * 12.92
    out[~lo] = 1.055 * np.power(x[~lo], 1.0 / 2.4) - 0.055
    return np.clip(out, 0.0, 1.0)


def load_raw(path: str, params: Optional[RawParams] = None,
             half_size: bool = False) -> Image.Image:
    """解码 RAW 为 8-bit sRGB PIL Image。

    流程：
    1. rawpy 以 16-bit 线性 ACES（AP0 宽色域）输出（gamma=(1,1), no_auto_bright）
    2. 曝光补偿、白平衡、高光重建在 rawpy 解码阶段完成（线性空间）
    3. ACES AP0 → 线性 sRGB 色域转换（否则色彩会偏饱和 / 色相偏移）
    4. ACES filmic tone mapping 把 HDR 压到 0~1
    5. sRGB gamma 编码 → uint8

    half_size=True 时只解半分辨率，速度约为全尺寸的 1/4，
    供界面拖动参数时做快速预览；最终保存/松手仍用全尺寸。
    """
    if rawpy is None:
        raise RuntimeError("未安装 rawpy。请运行：uv pip install --python .venv/Scripts/python.exe rawpy")

    p = params or RawParams()
    if p.white_balance not in WB_MODES:
        raise ValueError(f"未知白平衡模式：{p.white_balance}")
    if p.demosaic not in DEMOSAIC_MODES:
        # 旧配方没有该字段或值非法时回退默认算法，不阻断解码
        from dataclasses import replace
        p = replace(p, demosaic="ahd")

    # 曝光基准 +1 EV：真实线性数据整体偏暗约一档，
    # 这是 LibRaw 未做 auto-scale 时的固有特性。基准 +1 EV 让画面亮度正常，
    # 用户的曝光补偿在此之上叠加。
    BASE_EV = 1.0
    with rawpy.imread(path) as raw:
        kw = dict(
            output_color=getattr(rawpy.ColorSpace, "ACES"),
            output_bps=16,
            gamma=(1, 1),            # 线性输出，不做 gamma
            no_auto_bright=True,     # 不让 LibRaw 自动拉伸，保留真实曝光
            half_size=half_size,     # 拖动预览用半尺寸，大幅提速
            use_camera_wb=p.white_balance == "as_shot",
            use_auto_wb=p.white_balance == "auto",
            exp_shift=2.0 ** (BASE_EV + p.exposure),  # 线性空间曝光补偿
            # 用 Clip（传感器饱和处截到白）而不是 Blend：LibRaw 的 Blend 在
            # 很多 Canon CR3 上会把整片过曝高光（亮窗、灯、天空）算成纯黑，
            # 出现「很亮的区域变黑」；Clip 与相机直出 JPG 一致，高光过渡交给
            # 后面的 filmic 曲线和高光压缩滑块处理。
            highlight_mode=getattr(rawpy.HighlightMode, "Clip"),
        )
        # 去马赛克算法：未知名称回退 AHD，保证老配方/坏数据也能解码
        alg_name = _DEMOSAIC_ENUM.get(p.demosaic, "AHD")
        kw["demosaic_algorithm"] = getattr(
            rawpy.DemosaicAlgorithm, alg_name, rawpy.DemosaicAlgorithm.AHD
        )
        # 非相机/自动白平衡：用查表增益覆盖（rawpy 需要 RGGB 四个数）。
        # 增益在 rawpy 解码阶段已应用，不需要在后面重复乘。
        if p.white_balance in _WB_GAIN:
            gr, gg, gb = _WB_GAIN[p.white_balance]
            kw["use_camera_wb"] = False
            kw["user_wb"] = [gr, gg, gb, gg]

        linear16 = raw.postprocess(**kw)

    # 16-bit 线性 → float 0~1（可能超过 1，HDR 由 tone mapping 处理）
    linear = linear16.astype(np.float32) / 65535.0

    # 高光软压缩：把超过阈值的亮度按强度往回拉，保留更多层次。
    # 阈值 0.8 以上才算高光；recover=1 时最多把超出部分压掉 60%。
    if p.highlight_recover > 0.0:
        knee = 0.8
        amount = min(1.0, max(0.0, p.highlight_recover)) * 0.6
        over = np.maximum(linear - knee, 0.0)
        linear = linear - over * amount * (over / (over + 0.2))

    # ACES AP0 宽色域 → 线性 sRGB，再做 tone mapping 与 sRGB gamma
    linear = _ap0_to_srgb(linear)

    # ACES filmic tone mapping，强度可混合（0 = 纯线性截断，1 = 完整 filmic）
    toned = _aces_filmic(linear)
    if p.tone_strength < 1.0:
        toned = linear * (1.0 - p.tone_strength) + toned * p.tone_strength
        toned = np.clip(toned, 0.0, 1.0)

    srgb = _linear_to_srgb(toned)
    return Image.fromarray((srgb * 255.0 + 0.5).astype(np.uint8), "RGB")
