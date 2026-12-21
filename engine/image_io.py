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


def read_exif(path: str) -> bytes:
    """从图片读取原始 EXIF 数据（字节串），供导出时写回。

    没有 EXIF 时返回空 bytes。读不到（损坏/不支持）也返回空 bytes，
    不抛异常——EXIF 只是附加信息，不该让导出失败。
    """
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return b""
            return exif.tobytes()
    except Exception:
        return b""


def to_bytes(image: Image.Image) -> bytes:
    """把图像导出成连续的 RGB 字节串，供 Qt 显示用。"""
    return image.tobytes()


def fit_long_edge(image: Image.Image, max_edge: int) -> Image.Image:
    """按长边限制等比缩小图像；已经小于限制时原样返回。

    max_edge <= 0 表示不缩放。用 LANCZOS 重采样，缩图质量好。
    """
    if not max_edge or max_edge <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_edge:
        return image
    scale = max_edge / longest
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new_size, Image.LANCZOS)


def save_image(image: Image.Image, path: str, quality: int = 95,
               exif: bytes = b"", max_edge: int = 0) -> None:
    """把图像保存到指定路径。

    扩展名决定格式：.jpg 存 JPEG，.png 存 PNG。
    quality: JPEG 质量 1~95，越高体积越大；PNG 忽略此参数。
    exif: 从原图读出的 EXIF 字节串，写回导出文件（PNG/JPEG 均支持）。
    max_edge: 长边像素上限，>0 时先等比缩小再保存，0 表示原尺寸。
    """
    out = fit_long_edge(image, max_edge)
    kwargs = {}
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    if ext in ("jpg", "jpeg"):
        kwargs["quality"] = max(1, min(95, quality))
        kwargs["optimize"] = True
    if exif:
        kwargs["exif"] = exif
    out.save(path, **kwargs)
