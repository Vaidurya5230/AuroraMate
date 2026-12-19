"""蒙版样张：演示局部调整的原理。

生成三栏对比图：原图 | 蒙版 | 局部调整后。
蒙版里白色=调整完全生效，黑色=完全不生效，灰色=部分生效。
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 400, 300


def make_scene():
    """程序化画一张有明显明暗层次的场景：黄昏天空 + 山 + 亮着的窗。"""
    img = Image.new("RGB", (W, H))
    px = img.load()
    # 天空：上深蓝到下暖橙的渐变
    for y in range(H):
        t = y / H
        r = int(30 + 200 * t ** 2)
        g = int(40 + 120 * t ** 2)
        b = int(90 + 60 * (1 - t))
        for x in range(W):
            px[x, y] = (r, g, b)
    d = ImageDraw.Draw(img)
    # 远山剪影
    d.polygon([(0, 220), (90, 140), (170, 200), (260, 120), (360, 210), (400, 170), (400, 300), (0, 300)],
              fill=(35, 30, 45))
    # 一栋房子，墙上有一扇亮着的窗（局部调整的目标）
    d.rectangle([150, 190, 260, 300], fill=(50, 42, 48))
    d.rectangle([175, 215, 210, 255], fill=(230, 190, 110))  # 亮窗
    d.rectangle([220, 215, 245, 255], fill=(200, 165, 100))  # 另一扇窗
    # 房子整体偏暗，作为局部提亮的对象
    d.rectangle([150, 190, 260, 300], outline=(20, 18, 22), width=2)
    return img


def make_mask():
    """蒙版：房子区域是白色（生效），其余黑色（不生效），边缘柔和过渡。"""
    yy, xx = np.mgrid[0:H, 0:W]
    # 以房子中心为圆心的柔和圆形渐变
    cx, cy = 205, 255
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    radius = 110
    mask = np.clip((radius - dist) / 40.0, 0, 1)  # 边缘 40px 内柔和过渡
    return mask


def apply_local_brightness(image, mask, amount=70):
    """只在蒙版白色处提亮。原图不变，返回新图。"""
    arr = np.asarray(image).astype(np.float32)
    out = arr + (mask[:, :, None] * amount)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def add_label(img, text):
    """在图下方加一行文字说明。"""
    canvas = Image.new("RGB", (W, H + 34), (245, 245, 245))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    except Exception:
        font = ImageFont.load_default()
    d.text((W // 2, H + 7), text, fill=(40, 40, 40), font=font, anchor="ma")
    return canvas


def main():
    scene = make_scene()
    mask = make_mask()
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), "L").convert("RGB")
    adjusted = apply_local_brightness(scene, mask, amount=70)

    panels = [
        add_label(scene, "原图（房子偏暗）"),
        add_label(mask_img, "蒙版（白=生效）"),
        add_label(adjusted, "局部提亮后"),
    ]

    sheet = Image.new("RGB", (W * 3, H + 34), (255, 255, 255))
    for i, panel in enumerate(panels):
        sheet.paste(panel, (i * W, 0))

    out_path = "D:/Programs/AuroraMate/samples/mask_sample.png"
    sheet.save(out_path)
    print("样张已生成:", out_path)


if __name__ == "__main__":
    main()
