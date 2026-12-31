"""LaMa AI 消除引擎：ONNX Runtime 本地推理，不上传任何图片。

模型为 Apache-2.0 的 big-lama ONNX 导出，输入固定 512×512：
  image: [1, 3, 512, 512] float32，RGB 0~1
  mask:  [1, 1, 512, 512] float32，1 表示需要修复的区域
  output:[1, 3, 512, 512] float32，RGB（不同导出可能是 0~1 或 0~255，运行时探测）

任意尺寸图片的处理方式：围绕蒙版外接框裁一块（带上下文 padding），
缩放成 512×512 推理，再把结果缩放回原尺寸，只在蒙版范围内融合回原图。
这样不会把整张大图塞进模型，也不会改动蒙版之外的像素。
"""

from __future__ import annotations

import os
import threading

import numpy as np
from PIL import Image

from .env_paths import activate_runtime, models_dir

MODEL_NAME = "lama_fp32.onnx"
INPUT_SIZE = 512
MIN_CONTEXT = 32          # 蒙版周围至少保留的上下文像素
CONTEXT_RATIO = 0.5       # 额外上下文 = 蒙版较大边的 50%

DEFAULT_MODEL_PATH = os.path.join(models_dir(), MODEL_NAME)


def mask_to_float(mask) -> np.ndarray:
    """把 PIL / ndarray 蒙版统一成 0~1 的 float32 二维数组。"""
    if isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"))
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
    arr = arr.astype(np.float32)
    if arr.max(initial=0.0) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


class Inpainter:
    """懒加载的 LaMa 消除器；首次调用才加载模型，普通修图不受影响。"""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._session = None
        self._output_scale = 255.0
        self._force_cpu = False
        self._lock = threading.Lock()

    def set_force_cpu(self, enabled: bool = True):
        """释放当前会话并强制之后只用 CPU（GPU 推理失败时降级用）。"""
        self._force_cpu = bool(enabled)
        self._session = None

    def available(self) -> bool:
        """依赖和模型文件是否齐全，供界面给出友好提示。"""
        if not os.path.exists(self.model_path):
            return False
        activate_runtime()
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_session(self):
        if self._session is None:
            activate_runtime()
            import onnxruntime as ort

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"找不到 LaMa 模型：{self.model_path}\n"
                    "请下载 lama_fp32.onnx（约 208MB）放到 ai/models/ 目录。"
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
            providers = ["CPUExecutionProvider"]
            if not self._force_cpu:
                try:
                    import torch
                    available = ort.get_available_providers()
                    if torch.cuda.is_available() and "CUDAExecutionProvider" in available:
                        providers.insert(0, "CUDAExecutionProvider")
                except Exception:
                    pass
            try:
                self._session = ort.InferenceSession(self.model_path, opts, providers=providers)
            except Exception:
                # 没装 CUDA provider 时自动退回 CPU，不让用户手动折腾
                self._session = ort.InferenceSession(self.model_path, opts,
                                                     providers=["CPUExecutionProvider"])
            self._output_scale = self._detect_output_scale()
        return self._session

    def _detect_output_scale(self) -> float:
        """探测输出是 0~1 还是 0~255，避免不同导出的模型颜色差 255 倍。"""
        mid = np.full((1, 3, INPUT_SIZE, INPUT_SIZE), 0.5, dtype=np.float32)
        empty = np.zeros((1, 1, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        out = self._session.run(None, {"image": mid, "mask": empty})[0]
        return 255.0 if float(np.max(out)) > 1.5 else 1.0

    def _infer(self, crop: Image.Image, mask: np.ndarray) -> Image.Image:
        session = self._get_session()
        rgb = np.asarray(crop.convert("RGB"), dtype=np.float32) / 255.0
        image = np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)
        mask4 = mask[None, None].astype(np.float32)
        # 分通道缩放，避免多通道数组直接 resize 时通道错位
        image_s = np.stack([
            np.asarray(
                Image.fromarray(np.clip(image[0, c] * 255.0, 0, 255).astype(np.uint8), "L")
                .resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32
            ) / 255.0
            for c in range(3)
        ])[None]
        mask_s = np.asarray(
            Image.fromarray((mask4[0, 0] * 255).astype(np.uint8), "L").resize(
                (INPUT_SIZE, INPUT_SIZE), Image.BILINEAR
            ), dtype=np.float32
        )[None, None] / 255.0

        with self._lock:
            out = session.run(None, {"image": image_s, "mask": mask_s})[0]
        out = out[0].transpose(1, 2, 0) / self._output_scale
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out, "RGB").resize(crop.size, Image.LANCZOS)

    def inpaint(self, image: Image.Image, mask, context_ratio: float = CONTEXT_RATIO) -> Image.Image:
        """修复 image 中 mask 标记的区域，返回同尺寸的新图（原图不变）。

        mask 为 0~1 或 0~255 的灰度图；空蒙版时直接返回副本。
        """
        base = image.convert("RGB")
        m = mask_to_float(mask)
        if m.shape != (base.height, base.width):
            raise ValueError("蒙版尺寸必须和图片一致")
        ys, xs = np.where(m > 0.5)
        if ys.size == 0:
            return base.copy()

        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        span = max(x1 - x0, y1 - y0)
        pad = max(int(span * context_ratio), MIN_CONTEXT)
        x0, x1 = max(0, x0 - pad), min(base.width, x1 + pad)
        y0, y1 = max(0, y0 - pad), min(base.height, y1 + pad)

        crop = base.crop((x0, y0, x1, y1))
        crop_mask = m[y0:y1, x0:x1]
        filled = self._infer(crop, crop_mask)

        # 只在蒙版内融合；边缘做轻微羽化，消除缩放带来的接缝
        try:
            import cv2
            alpha = cv2.GaussianBlur(crop_mask, (0, 0), 1.2)
        except ImportError:
            alpha = crop_mask
        # 羽化只作用于蒙版内部，蒙版外严格保持原像素
        alpha = np.clip(alpha, 0.0, 1.0) * (crop_mask > 0.5).astype(np.float32)
        alpha = alpha[..., None]
        before = np.asarray(crop, dtype=np.float32)
        after = np.asarray(filled, dtype=np.float32)
        merged = np.clip(before * (1.0 - alpha) + after * alpha, 0, 255).astype(np.uint8)

        result = base.copy()
        result.paste(Image.fromarray(merged, "RGB"), (x0, y0))
        return result


_SHARED_INPAINTER = None


def get_inpainter(model_path: str | None = None) -> "Inpainter":
    """返回共享的 LaMa 消除器实例，复用已加载的 onnxruntime 会话。

    传入非默认路径时返回独立实例（命令行/测试用）。
    """
    global _SHARED_INPAINTER
    if model_path is not None and os.path.abspath(model_path) != os.path.abspath(DEFAULT_MODEL_PATH):
        return Inpainter(model_path)
    if _SHARED_INPAINTER is None:
        _SHARED_INPAINTER = Inpainter(DEFAULT_MODEL_PATH)
    return _SHARED_INPAINTER


def inpaint(image: Image.Image, mask, model_path: str | None = None) -> Image.Image:
    """便捷函数：默认复用共享会话；指定其它模型路径时创建一次性实例。"""
    return get_inpainter(model_path).inpaint(image, mask)
