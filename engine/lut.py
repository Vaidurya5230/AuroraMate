"""3D LUT 滤镜引擎。

读取标准的 .cube 3D LUT 文件，用 NumPy 向量化做三线性插值，
把滤镜作用到 RGB 图像上。支持强度混合（0~1）。

这个文件是 AuroraMate 自己实现的，不含 spektrafilm 的任何代码，
因此保持 MIT 许可。LUT 预设文件本身若是 spektrafilm 产出的，
按 CC BY-SA 4.0 单独署名（见 resources/luts/CREDITS.md）。
"""

import os

import numpy as np


class LUT:
    """一个 3D LUT：table 形状为 (N, N, N, 3)，取值 0~1。"""

    def __init__(self, table, name=""):
        self.table = np.asarray(table, dtype=np.float32)
        self.name = name
        self.size = self.table.shape[0]

    def apply(self, rgb, strength=1.0):
        """把 LUT 作用到 RGB 图像，返回同形状 float32 数组（0~1）。

        rgb: (H, W, 3) float32，范围 0~1。
        strength: 0=原图，1=完整滤镜。
        """
        rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        n = self.size
        scale = n - 1

        # 每个通道的格点坐标与小数部分
        idx = rgb * scale
        lo = np.floor(idx).astype(np.int32)
        hi = np.minimum(lo + 1, n - 1)
        f = idx - lo  # (H, W, 3) 插值权重

        t = self.table
        x0, x1 = lo[..., 0], hi[..., 0]
        y0, y1 = lo[..., 1], hi[..., 1]
        z0, z1 = lo[..., 2], hi[..., 2]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

        # 沿 z(蓝) → y(绿) → x(红) 三个轴依次插值，每步用 gather，
        # 避免一次构造 (H,W,8,3) 的大临时数组
        wz = fz[..., None]  # (H,W,1)
        # 蓝轴：t[x,y,z0] 与 t[x,y,z1] → 先在 (H,W) 上索引 x,y
        c00 = t[x0, y0, z0] * (1 - wz) + t[x0, y0, z1] * wz
        c01 = t[x0, y1, z0] * (1 - wz) + t[x0, y1, z1] * wz
        c10 = t[x1, y0, z0] * (1 - wz) + t[x1, y0, z1] * wz
        c11 = t[x1, y1, z0] * (1 - wz) + t[x1, y1, z1] * wz
        # 绿轴
        wy = fy[..., None]
        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy
        # 红轴
        wx = fx[..., None]
        mapped = c0 * (1 - wx) + c1 * wx

        if strength >= 1.0:
            return np.clip(mapped, 0.0, 1.0)
        return np.clip(rgb * (1.0 - strength) + mapped * strength, 0.0, 1.0)


def load_cube(path):
    """读取 .cube 文件，返回 LUT 对象。

    支持 TITLE、LUT_3D_SIZE、DOMAIN_MIN/MAX、# 注释。
    .cube 规范中数据按红最快、绿次之、蓝最慢排列；加载后统一转成
    内部 [红, 绿, 蓝] 轴顺序，与 LUT.apply() 的索引一致。
    """
    size = None
    domain_min = np.zeros(3, dtype=np.float32)
    domain_max = np.ones(3, dtype=np.float32)
    title = ""
    values = []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            if key == "TITLE":
                title = " ".join(parts[1:]).strip().strip('"').strip("'")
            elif key == "LUT_3D_SIZE":
                size = int(parts[1])
            elif key == "DOMAIN_MIN":
                domain_min = np.array([float(v) for v in parts[1:4]], dtype=np.float32)
            elif key == "DOMAIN_MAX":
                domain_max = np.array([float(v) for v in parts[1:4]], dtype=np.float32)
            elif key == "LUT_1D_SIZE":
                raise ValueError("这个滤镜是 1D LUT，本引擎只支持 3D LUT")
            else:
                try:
                    values.append([float(v) for v in parts[:3]])
                except ValueError:
                    continue

    if size is None:
        raise ValueError(f"不是合法的 3D LUT（缺少 LUT_3D_SIZE）：{path}")
    expected = size ** 3
    if len(values) != expected:
        raise ValueError(f"LUT 数据点数不对：期望 {expected}，实际 {len(values)}：{path}")

    data = np.array(values, dtype=np.float32)
    span = domain_max - domain_min
    span[span == 0] = 1.0
    data = (data - domain_min) / span  # 归一到 0~1

    # .cube 规范：红通道变化最快，蓝通道变化最慢。
    # reshape 后 data[i,j,k] 的 i=蓝、j=绿、k=红；而 apply() 按
    # table[红,绿,蓝] 取索引，所以把前两个轴对调，修正红蓝交换。
    table = data.reshape(size, size, size, 3).transpose(2, 1, 0, 3)
    # 用文件名作为显示名（可读的中文名），TITLE 仅作后备
    filename = os.path.splitext(os.path.basename(path))[0]
    name = filename if filename else title
    return LUT(table, name=name)


def apply_lut_to_image(image, lut, strength=1.0):
    """对 PIL Image 应用 LUT，返回新的 PIL Image。strength 0~1。"""
    from PIL import Image
    from .image_io import to_bytes

    w, h = image.size
    arr = np.frombuffer(to_bytes(image), dtype=np.uint8).astype(np.float32).reshape(h, w, 3)
    out = lut.apply(arr / 255.0, strength)
    clipped = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", (w, h), clipped.tobytes())


def load_luts(directory):
    """加载目录下所有 .cube，返回 [(显示名, LUT), ...]，按文件名排序。"""
    results = []
    if not os.path.isdir(directory):
        return results
    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(".cube"):
            continue
        try:
            lut = load_cube(os.path.join(directory, name))
            results.append((lut.name, lut))
        except Exception:
            # 单个 LUT 坏了不影响其他预设
            continue
    return results


def validate_lut(lut, tolerance=0.12):
    """检查 LUT 的结构与红蓝轴顺序，返回 (是否通过, 问题列表)。

    这里不要求恒等——风格化 LUT 本来就会改变颜色。只抓两类致命问题：
    1. 数据损坏（NaN、越界、形状不对）；
    2. 红蓝轴颠倒（纯红被映射成蓝、纯蓝被映射成红）。
    第二批内置 LUT 就是靠这道闸门筛查的，避免再次出现反相滤镜。
    """
    reasons = []
    table = np.asarray(lut.table, dtype=np.float32)
    if table.ndim != 4 or table.shape[3] != 3:
        return False, ["LUT 表结构不合法"]
    if table.shape[0] != table.shape[1] or table.shape[1] != table.shape[2]:
        return False, ["LUT 三个轴尺寸不一致"]
    if not np.all(np.isfinite(table)):
        reasons.append("LUT 含无效数值（NaN 或无穷）")
    if table.min() < -0.05 or table.max() > 1.05:
        reasons.append("LUT 数值超出 0~1 范围")

    probes = (
        ("纯红", np.array([[1.0, 0.0, 0.0]], dtype=np.float32), 0, 2),
        ("纯蓝", np.array([[0.0, 0.0, 1.0]], dtype=np.float32), 2, 0),
    )
    for label, color, dominant, other in probes:
        out = lut.apply(color, 1.0)[0]
        if out[other] > out[dominant] + tolerance:
            names = ("红", "绿", "蓝")
            reasons.append(
                f"{label}被映射成了偏{names[other]}的颜色，红蓝轴可能颠倒"
            )

    gray = lut.apply(np.array([[0.5, 0.5, 0.5]], dtype=np.float32), 1.0)[0]
    if float(gray.max() - gray.min()) > 0.35:
        reasons.append("中灰被严重染色，可能不是正常的胶片 LUT")
    return (not reasons), reasons
