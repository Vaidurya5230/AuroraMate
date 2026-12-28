"""命令行验证 LaMa 消除效果：生成一张带障碍物的测试图并把它擦掉。

用法：
    .venv/Scripts/python.exe ai/demo_inpaint.py [可选图片路径]

不传图片时用程序生成的测试图；结果保存在 ai/output/。
"""

import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT_DIR = os.path.join(ROOT, "ai", "output")


def make_test_image():
    w, h = 600, 400
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(1, h - 1)
        arr[y, :, 0] = int(120 + 100 * t)
        arr[y, :, 1] = int(170 + 55 * t)
        arr[y, :, 2] = int(225 - 60 * t)
    img = Image.fromarray(arr, "RGB")
    d = ImageDraw.Draw(img)
    d.rectangle((280, 70, 315, 300), fill=(190, 60, 45))   # 要被擦掉的柱子
    d.ellipse((268, 60, 327, 105), fill=(210, 80, 55))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle((260, 50, 335, 315), fill=255)
    return img, mask


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(sys.argv) > 1:
        image = Image.open(sys.argv[1]).convert("RGB")
        w, h = image.size
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rectangle((w // 3, h // 3, w * 2 // 3, h * 2 // 3), fill=255)
        print(f"使用图片 {sys.argv[1]}，自动遮住中央矩形区域")
    else:
        image, mask = make_test_image()
        print("使用程序生成的测试图（天空背景 + 一根柱子）")

    image.save(os.path.join(OUT_DIR, "inpaint_before.png"))
    mask.save(os.path.join(OUT_DIR, "inpaint_mask.png"))

    from ai.inpaint_engine import Inpainter
    engine = Inpainter()
    if not engine.available():
        raise SystemExit("缺少模型或 onnxruntime，请先安装依赖并下载 lama_fp32.onnx")

    t0 = time.perf_counter()
    result = engine.inpaint(image, mask)
    elapsed = time.perf_counter() - t0
    result.save(os.path.join(OUT_DIR, "inpaint_after.png"))

    a = np.asarray(image, dtype=np.int16)
    b = np.asarray(result, dtype=np.int16)
    m = np.asarray(mask) > 127
    outside = np.abs(a - b)[~m].max() if (~m).any() else 0
    print(f"完成：{image.size[0]}x{image.size[1]}，耗时 {elapsed:.2f} 秒")
    print(f"蒙版外最大像素变化：{outside}（应为 0）")
    print("结果已保存到 ai/output/inpaint_after.png")


if __name__ == "__main__":
    main()
