"""图像读写模块（engine 层）。

职责：把磁盘上的图片变成内存里的图像，以及把图像交给界面显示。
这一层完全不认识 Qt 窗口，只处理图像本身。
"""

from PIL import Image


def load_rgb(path: str) -> Image.Image:
    """打开图片并转成 RGB 模式，返回一份独立副本。

    转 RGB 是为了统一格式：JPEG 是 RGB，PNG 可能是 RGBA，
    统一成 RGB 后，后面第 4 步做像素运算就不用分情况处理。
    """
    with Image.open(path) as img:
        return img.convert("RGB").copy()


def to_bytes(image: Image.Image) -> bytes:
    """把图像导出成连续的 RGB 字节串，供 Qt 显示用。"""
    return image.tobytes()


def save_image(image: Image.Image, path: str) -> None:
    """把图像保存到指定路径。

    扩展名决定格式：.jpg 存 JPEG，.png 存 PNG。
    """
    image.save(path)
