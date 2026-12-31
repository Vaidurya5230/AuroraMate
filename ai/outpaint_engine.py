"""LaMa AI 扩图引擎：把原图四周扩展，并用本机模型补全新画布。

复用 AI 消除的 `lama_fp32.onnx`（Apache-2.0），不额外下载模型：
  1. 先把原图用反射填充到四周扩展后的画布，作为补全的起点；
  2. 把原图以外的环形区域标成待修复，交给 LaMa 推理；
  3. 用反射填充在靠近原图边界处做平滑过渡，避免接缝和暗边；
  4. 中心原图区域逐像素恢复成原图，保证内容不被模型改动。

LaMa 固定 512×512 输入，适合做小幅 / 中幅画布扩展；扩出的区域是模型推测
的纹理，不保证与真实场景完全一致。
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .inpaint_engine import DEFAULT_MODEL_PATH as LAMA_MODEL_PATH
from .inpaint_engine import Inpainter, get_inpainter

DEFAULT_RATIO = 0.2
RATIO_CHOICES = (0.1, 0.2, 0.3)


def expand_padding(width: int, height: int,
                   ratio: float = DEFAULT_RATIO) -> tuple[int, int]:
    """按比例计算四周各边要扩展的像素数，返回 (pad_x, pad_y)。"""
    if width <= 0 or height <= 0:
        raise ValueError("图片尺寸必须大于 0")
    ratio = float(ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError("扩展比例必须在 0~1 之间")
    return max(1, int(round(width * ratio))), max(1, int(round(height * ratio)))


def pad_mask(mask, pad_x: int, pad_y: int) -> np.ndarray:
    """把已有蒙版放进扩展后的画布中心，四周补 0，保留相对位置。"""
    if pad_x < 0 or pad_y < 0:
        raise ValueError("扩展像素不能为负数")
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = arr.astype(np.float32)
    if arr.size and float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    out = np.zeros((arr.shape[0] + pad_y * 2, arr.shape[1] + pad_x * 2),
                   dtype=np.float32)
    out[pad_y:pad_y + arr.shape[0], pad_x:pad_x + arr.shape[1]] = arr
    return out


class Outpainter:
    """懒加载的 LaMa 扩图器；只有真正点扩图时才加载模型。"""

    def __init__(self, model_path: str | None = None, inpainter=None):
        self.model_path = model_path or LAMA_MODEL_PATH
        if inpainter is not None:
            self._inpainter = inpainter
        elif model_path is None or os.path.abspath(model_path) == os.path.abspath(LAMA_MODEL_PATH):
            # 默认与 AI 消除共用同一个 LaMa 会话，避免重复加载 ~200MB 模型
            self._inpainter = get_inpainter()
        else:
            self._inpainter = Inpainter(self.model_path)

    def available(self) -> bool:
        """依赖和模型文件是否齐全，供界面给出友好提示。"""
        return self._inpainter.available()

    def set_force_cpu(self, enabled: bool = True):
        """GPU 推理失败时把底层 LaMa 消除器切换到 CPU。"""
        self._inpainter.set_force_cpu(enabled)

    def outpaint(self, image: Image.Image,
                 ratio: float = DEFAULT_RATIO) -> Image.Image:
        """四周各扩展 ratio 比例，返回更大的新图；原图不变。"""
        base = image.convert("RGB")
        width, height = base.size
        pad_x, pad_y = expand_padding(width, height, ratio)
        out_w, out_h = width + pad_x * 2, height + pad_y * 2

        src = np.asarray(base, dtype=np.uint8)
        # 反射预填充给模型一个合理的起始画面；极端小图退回边缘复制
        try:
            padded = np.pad(
                src, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect"
            )
        except ValueError:
            padded = np.pad(
                src, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge"
            )
        canvas = Image.fromarray(padded, "RGB")

        # 外圈为待修复区域，中心原图为已知内容
        ring_mask = np.ones((out_h, out_w), dtype=np.float32)
        ring_mask[pad_y:pad_y + height, pad_x:pad_x + width] = 0.0

        filled = self._inpainter.inpaint(canvas, ring_mask)
        if filled.size != canvas.size:
            filled = filled.convert("RGB").resize(canvas.size, Image.LANCZOS)

        # 靠近原图边界处从反射预填充平滑过渡到模型补全，消除硬接缝
        feather = max(2.0, min(32.0, min(pad_x, pad_y) * 0.3))
        xx = np.arange(out_w, dtype=np.float32)
        yy = np.arange(out_h, dtype=np.float32)
        dx = np.maximum(
            np.maximum(pad_x - xx, xx - (pad_x + width - 1)), 0.0
        )
        dy = np.maximum(
            np.maximum(pad_y - yy, yy - (pad_y + height - 1)), 0.0
        )
        dist = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
        t = np.clip(1.0 - dist / feather, 0.0, 1.0)
        weight = (t * t * (3.0 - 2.0 * t))[..., None]  # 1=靠原图，0=靠模型

        model_out = np.asarray(filled, dtype=np.float32)
        blended = (
            model_out * (1.0 - weight) + padded.astype(np.float32) * weight
        )
        # 中心区域严格保持原图像素（原图本身不允许被生成模型改写）
        blended[pad_y:pad_y + height, pad_x:pad_x + width] = src
        out = np.clip(blended, 0, 255).astype(np.uint8)
        return Image.fromarray(out, "RGB")


_SHARED_OUTPAINTER = None


def get_outpainter(model_path: str | None = None) -> "Outpainter":
    """返回共享的扩图器实例（内部复用共享 LaMa 会话）。"""
    global _SHARED_OUTPAINTER
    if model_path is not None and os.path.abspath(model_path) != os.path.abspath(LAMA_MODEL_PATH):
        return Outpainter(model_path)
    if _SHARED_OUTPAINTER is None:
        _SHARED_OUTPAINTER = Outpainter()
    return _SHARED_OUTPAINTER


def outpaint(image: Image.Image, ratio: float = DEFAULT_RATIO,
             model_path: str | None = None) -> Image.Image:
    """便捷函数：默认复用共享会话；指定其它模型路径时创建一次性实例。"""
    return get_outpainter(model_path).outpaint(image, ratio)
