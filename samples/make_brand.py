"""生成 AuroraMate 品牌资源：应用图标 + 启动画面。

程序化绘制，不依赖图片素材或 AI 生成。
输出：
  resources/app_icon.ico   多尺寸应用图标
  resources/splash.png     启动画面
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RES = "D:/Programs/AuroraMate/resources"


def font(size, bold=False):
    """尽量用微软雅黑，失败退回默认字体。"""
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def aurora_background(size, seed=7):
    """生成极光渐变背景：深蓝夜空 + 几条青绿/紫色极光带。"""
    w = h = size
    yy, xx = np.mgrid[0:h, 0:w]
    x = xx / w
    y = yy / h

    # 夜空底色：上深蓝，下略暖
    r = 8 + 20 * y
    g = 12 + 18 * y
    b = 32 + 30 * (1 - y)
    arr = np.stack([r, g, b], axis=-1).astype(np.float32)

    # 三条极光带，用正弦曲线定义位置， gaussian 衰减出柔和边缘
    rng = np.random.default_rng(seed)
    bands = [
        (0.30, 0.10, (60, 230, 180)),   # 青绿
        (0.45, 0.14, (90, 150, 240)),   # 蓝
        (0.60, 0.09, (170, 110, 230)),  # 紫
    ]
    for base, width, color in bands:
        wave = base + 0.06 * np.sin(2 * np.pi * (x * 1.5) + seed) \
                    + 0.03 * np.sin(2 * np.pi * (x * 3.0) + seed * 2)
        d = (y - wave) / width
        intensity = np.exp(-(d ** 2)) * (0.55 + 0.45 * np.sin(x * np.pi))
        for c in range(3):
            arr[:, :, c] += intensity * color[c]

    # 星点
    for _ in range(40):
        sx, sy = rng.integers(0, w), rng.integers(0, int(h * 0.55))
        if arr[sy, sx].sum() < 120:
            arr[sy, sx] += 120

    return np.clip(arr, 0, 255).astype(np.uint8)


def make_icon():
    """应用图标：圆角极光背景 + 中央镜头光圈符号。"""
    S = 512
    bg = Image.fromarray(aurora_background(S), "RGB")
    # 圆形裁切遮罩
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse((8, 8, S - 8, S - 8), fill=255)
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    icon.paste(bg, (0, 0), mask)

    d = ImageDraw.Draw(icon)
    cx = cy = S / 2

    # 镜头外圈
    for r, width, alpha in [(150, 14, 230), (120, 5, 150)]:
        d.ellipse((cx - r, cy - r, cx + r, cy + r),
                  outline=(255, 255, 255, alpha), width=width)

    # 六片光圈叶片（旋转的菱形）
    for i in range(6):
        ang = math.radians(i * 60 + 15)
        pts = []
        for a, rad in [(ang, 45), (ang + 0.5, 105), (ang + 1.9, 105), (ang + 2.5, 45)]:
            pts.append((cx + math.cos(a) * rad, cy + math.sin(a) * rad))
        d.polygon(pts, fill=(255, 255, 255, 28))
        d.line(pts + [pts[0]], fill=(255, 255, 255, 170), width=4)

    # 中心亮点
    d.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), fill=(255, 255, 255, 235))

    # 保存多尺寸 ico
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    icon.save(f"{RES}/app_icon.ico", sizes=sizes)
    # 另存一份大 PNG 供启动画面用
    icon.save(f"{RES}/app_icon.png")
    print("图标已生成: app_icon.ico / app_icon.png")


def make_splash():
    """启动画面：左侧图标，右侧应用名 + 标语。"""
    W, H = 720, 300
    canvas = Image.new("RGB", (W, H), (14, 18, 34))
    # 背景加一层极光渐变（拉宽）
    bg = Image.fromarray(aurora_background(300, seed=3), "RGB").resize((W, H))
    canvas = Image.blend(canvas, bg, 0.25)
    d = ImageDraw.Draw(canvas)

    # 左侧图标
    icon = Image.open(f"{RES}/app_icon.png").resize((200, 200), Image.LANCZOS)
    canvas.paste(icon, (40, 50), icon)

    # 右侧文字
    x = 280
    d.text((x, 92), "AuroraMate", fill=(245, 248, 255), font=font(52, bold=True))
    d.text((x, 165), "让每一道光，都恰到好处", fill=(150, 225, 210), font=font(22))
    d.text((x, 210), "v0.1  ·  正在启动...", fill=(150, 160, 185), font=font(16))

    # 底部细线
    d.line((40, H - 26, W - 40, H - 26), fill=(70, 95, 130), width=1)

    canvas.save(f"{RES}/splash.png")
    print("启动画面已生成: splash.png")


if __name__ == "__main__":
    make_icon()
    make_splash()
