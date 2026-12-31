"""界面常量（app 层）。

集中放置主窗口及拆分后的各 mixin 共用的界面常量，避免循环导入。
"""

from engine.adjust import (
    adjust_brightness,
    adjust_contrast,
    adjust_saturation,
    adjust_sharpness,
    adjust_temperature,
)

from .canvas import PhotoCanvas

OPEN_EXTS = (
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff",
    ".dng", ".nef", ".cr2", ".cr3", ".arw", ".raf", ".rw2", ".orf", ".pef",
)
OPEN_FILE_FILTER = (
    "照片和 RAW (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff "
    "*.dng *.nef *.cr2 *.cr3 *.arw *.raf *.rw2 *.orf *.pef);;所有文件 (*)"
)

ADJUSTMENTS = (
    ("亮度", "brightness", -255, 255),
    ("对比度", "contrast", -100, 100),
    ("饱和度", "saturation", -100, 100),
    ("色温", "temperature", -100, 100),
    ("锐化", "sharpness", -100, 100),
)
TONE_LABELS = ("黑色", "阴影", "中间调", "高光", "白色")
ZERO_STATE = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
# HSL 八色 × (色相, 饱和度, 明亮度)，顺序与 engine.hsl.HSL_CHANNELS 一致
ZERO_HSL = (0,) * 24
# 局部调整与全局调整共用同一组参数/范围，称为局部亮度/局部对比度/……
ZERO_LOCAL = (0, 0, 0, 0, 0)
# 效果页六项：暗角(强度/范围/柔和度) + 颗粒(强度/大小/色彩程度)
DEFAULT_EFFECTS = (0, 50, 50, 0, 2, 0)
EFFECT_NAMES = ("暗角强度", "暗角范围", "暗角柔和度", "颗粒强度", "颗粒大小", "颗粒色彩")
# 渲染链按这个顺序应用局部调整，键名与 ADJUSTMENTS 一致
ADJUST_FUNCS = {
    "brightness": adjust_brightness,
    "contrast": adjust_contrast,
    "saturation": adjust_saturation,
    "temperature": adjust_temperature,
    "sharpness": adjust_sharpness,
}

TOOLS = (
    ("AI 选区", PhotoCanvas.TOOL_AI),
    ("线性渐变", PhotoCanvas.TOOL_LINEAR),
    ("径向渐变", PhotoCanvas.TOOL_RADIAL),
    ("画笔", PhotoCanvas.TOOL_BRUSH),
    ("套索", PhotoCanvas.TOOL_LASSO),
)
