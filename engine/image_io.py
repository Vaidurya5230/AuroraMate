"""图像读写模块（engine 层）。

职责：把磁盘上的图片变成内存里的图像，以及把图像交给界面显示。
这一层完全不认识 Qt 窗口，只处理图像本身。

色彩管理约定：内部统一在 sRGB 空间处理。打开带 ICC 配置的照片时，
若配置不是 sRGB（如 Adobe RGB、Display P3），先用 LittleCMS 转换到 sRGB，
避免广色域照片显得发灰；导出时统一嵌入 sRGB ICC 配置，浏览器/看图软件
不会再把没有配置的文件猜成别的色彩空间。
"""

import io

from PIL import Image, ImageOps

try:
    from PIL import ImageCms
except Exception:  # pragma: no cover - Pillow 精简构建可能不带 LittleCMS
    ImageCms = None

ORIENTATION_TAG = 0x0112
_SRGB_ICC_CACHE = None


def srgb_icc_bytes() -> bytes:
    """返回内置 sRGB ICC 配置字节串，供导出时嵌入；不可用时返回空字节串。"""
    global _SRGB_ICC_CACHE
    if _SRGB_ICC_CACHE is None:
        try:
            if ImageCms is None:
                _SRGB_ICC_CACHE = b""
            else:
                profile = ImageCms.createProfile("sRGB")
                _SRGB_ICC_CACHE = ImageCms.ImageCmsProfile(profile).tobytes()
        except Exception:
            _SRGB_ICC_CACHE = b""
    return _SRGB_ICC_CACHE


def _icc_is_srgb(profile) -> bool:
    """粗略判断嵌入配置是否就是 sRGB（是则无需转换，省时间也避免细微取整误差）。"""
    try:
        desc = (ImageCms.getProfileDescription(profile) or "").lower()
    except Exception:
        return False
    return "srgb" in desc


def _convert_to_srgb(image: Image.Image, icc_profile: bytes) -> Image.Image:
    """把带 ICC 配置的图像转换到 sRGB；已经是 sRGB 或转换失败时返回原图。"""
    if not icc_profile or ImageCms is None:
        return image
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        if _icc_is_srgb(src):
            return image
        dst = ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(
            image, src, dst, renderingIntent=ImageCms.Intent.PERCEPTUAL,
            outputMode="RGB",
        )
        if converted is not None:
            return converted
    except Exception:
        # 配置损坏、色彩空间不匹配（如 CMYK 配置套在 RGB 像素上）时退回直接转 RGB
        pass
    return image


def load_rgb(path: str) -> Image.Image:
    """打开图片、按 EXIF 方向摆正、转换到 sRGB 并转成 RGB 模式，返回独立副本。

    手机竖拍照片常把像素存成横向、再用 EXIF Orientation 标记旋转；
    exif_transpose 会按标记旋转/翻转像素，这样显示和导出都是正的。
    带非 sRGB ICC 配置的图片（Adobe RGB / Display P3）先转换到 sRGB，
    与界面、滤镜、导出统一到同一色彩空间。
    转 RGB 是为了统一格式：JPEG 是 RGB，PNG 可能是 RGBA，
    统一成 RGB 后，后面第 4 步做像素运算就不用分情况处理。
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        icc = img.info.get("icc_profile")
        if img.mode != "RGB":
            # CMYK 带配置时不能先转 RGB（像素仍是 CMYK 编码），交给色彩管理直接转
            if img.mode != "CMYK":
                img = img.convert("RGB")
        if icc:
            img = _convert_to_srgb(img, icc)
        return img.convert("RGB").copy()


def read_exif(path: str) -> bytes:
    """从图片读取原始 EXIF 数据（字节串），供导出时写回。

    load_rgb 已经按 Orientation 摆正了像素，这里把方向标签归一为 1（正常），
    避免导出的图被看图软件再旋转一次。
    没有 EXIF 时返回空 bytes。读不到（损坏/不支持）也返回空 bytes，
    不抛异常——EXIF 只是附加信息，不该让导出失败。
    """
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return b""
            if ORIENTATION_TAG in exif:
                exif[ORIENTATION_TAG] = 1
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


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    import struct
    import zlib

    return (
        struct.pack(">I", len(data)) + kind + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _write_png16(path: str, arr16, icc: bytes = b"", exif: bytes = b"") -> None:
    """写 16-bit RGB PNG（PNG 规范：位深 16、颜色类型 2、每行前置过滤字节 0）。"""
    import struct
    import zlib

    h, w, _ = arr16.shape
    rows = arr16.astype(">u2").reshape(h, w * 3)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rows[y].tobytes())
    chunks = [
        _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)),
    ]
    if icc:
        chunks.append(_png_chunk(
            b"iCCP",
            b"sRGB IEC61966-2.1\x00\x00" + zlib.compress(icc, 9),
        ))
    if exif:
        payload = exif[6:] if exif.startswith(b"Exif\x00\x00") else exif
        chunks.append(_png_chunk(b"eXIf", payload))
    chunks.append(_png_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
    chunks.append(_png_chunk(b"IEND", b""))
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + b"".join(chunks))


def _write_tiff16(path: str, arr16, icc: bytes = b"") -> None:
    """写未压缩 16-bit RGB TIFF（小端，单条带，含 ICC 标签）。"""
    import struct

    h, w, _ = arr16.shape
    pixels = arr16.astype("<u2").tobytes()
    entries = [
        (256, 4, 1, struct.pack("<I", w)),                 # ImageWidth
        (257, 4, 1, struct.pack("<I", h)),                 # ImageLength
        (258, 3, 3, struct.pack("<HHH", 16, 16, 16)),      # BitsPerSample
        (259, 3, 1, struct.pack("<H", 1)),                 # Compression = none
        (262, 3, 1, struct.pack("<H", 2)),                 # RGB
        (273, 4, 1, struct.pack("<I", 8)),                 # StripOffsets
        (277, 3, 1, struct.pack("<H", 3)),                 # SamplesPerPixel
        (278, 4, 1, struct.pack("<I", h)),                 # RowsPerStrip
        (279, 4, 1, struct.pack("<I", len(pixels))),       # StripByteCounts
        (282, 5, 1, struct.pack("<II", 72, 1)),            # XResolution
        (283, 5, 1, struct.pack("<II", 72, 1)),            # YResolution
        (284, 3, 1, struct.pack("<H", 1)),                 # PlanarConfiguration
        (296, 3, 1, struct.pack("<H", 2)),                 # ResolutionUnit = inch
    ]
    if icc:
        entries.append((34675, 7, len(icc), icc))          # ICCProfile
    entries.sort(key=lambda item: item[0])

    ifd_offset = 8 + len(pixels)
    ifd_size = 2 + len(entries) * 12 + 4
    extra_offset = ifd_offset + ifd_size

    out = bytearray()
    out += b"II" + struct.pack("<HI", 42, ifd_offset)
    out += pixels
    out += struct.pack("<H", len(entries))
    extra = bytearray()
    for tag, typ, count, payload in entries:
        if len(payload) <= 4:
            value = payload.ljust(4, b"\x00")
        else:
            value = struct.pack("<I", extra_offset + len(extra))
            extra += payload
        out += struct.pack("<HHI", tag, typ, count) + value
    out += struct.pack("<I", 0)  # 下一个 IFD 偏移（无）
    out += extra
    with open(path, "wb") as fh:
        fh.write(bytes(out))


def save_image(image: Image.Image, path: str, quality: int = 95,
               exif: bytes = b"", max_edge: int = 0, bits: int = 8) -> None:
    """把图像保存到指定路径。

    扩展名决定格式：.jpg 存 JPEG，.png 存 PNG，.tif/.tiff 存 TIFF。
    quality: JPEG 质量 1~95，越高体积越大；PNG/TIFF 忽略此参数。
    exif: 从原图读出的 EXIF 字节串，写回导出文件（PNG/JPEG 均支持）。
    max_edge: 长边像素上限，>0 时先等比缩小再保存，0 表示原尺寸。
    bits: 8 或 16。16 位仅对 PNG / TIFF 生效（JPEG 始终 8 位）。
        当前渲染管线内部是 8-bit，16 位输出会把最终结果线性扩展到
        16-bit 容器（v × 257），用于给后期软件提供 16-bit 输入；
        不会凭空恢复已被 8-bit 截断的精度。
    导出统一嵌入 sRGB ICC 配置（不可用时跳过），避免看图软件按未知色彩空间猜测。
    """
    out = fit_long_edge(image, max_edge)
    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    icc = srgb_icc_bytes()
    if bits == 16 and ext in ("png", "tif", "tiff"):
        import numpy as np

        rgb = np.asarray(out.convert("RGB"), dtype=np.uint8)
        arr16 = rgb.astype(np.uint16) * 257
        if ext == "png":
            _write_png16(path, arr16, icc=icc, exif=exif)
        else:
            _write_tiff16(path, arr16, icc=icc)
        return
    kwargs = {}
    if ext in ("jpg", "jpeg"):
        kwargs["quality"] = max(1, min(95, quality))
        kwargs["optimize"] = True
    if exif:
        kwargs["exif"] = exif
    if icc:
        kwargs["icc_profile"] = icc
    out.save(path, **kwargs)
