"""预览图模块（engine 层）。

大图（如 6000×4000）如果每次调整都在全分辨率上做，
内存和耗时都会爆。做法：
- 界面编辑/显示用缩略图（长边限制在 MAX_EDGE）
- 保存时用同样的参数在原图全分辨率重算

这样既流畅，又不损失最终画质。
"""

from PIL import Image

MAX_EDGE = 1400


def make_preview(image: Image.Image, max_edge: int = MAX_EDGE) -> Image.Image:
    """生成预览图：长边不超过 max_edge，保持比例。小图原样返回。"""
    w, h = image.size
    longest = max(w, h)
    if longest <= max_edge:
        return image.copy()
    scale = max_edge / longest
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.LANCZOS)


def needs_preview(image: Image.Image, max_edge: int = MAX_EDGE) -> bool:
    return max(image.size) > max_edge
