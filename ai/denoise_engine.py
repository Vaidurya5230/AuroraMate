"""SCUNet 图像降噪引擎（ONNX Runtime，本地离线推理）。

模型：Rennart/RennartDenoise-onnx 的 scunet_color_real_psnr.onnx（MIT，源自
Kai Zhang 等 cszn/SCUNet），输入 [1,3,H,W] float32 0~1，输出同形。
大图按块推理 + 重叠羽化拼接；超大图在缩小图上求噪声残差再叠回原图，
既控制显存/耗时，又保留原图的真实细节。
"""

from __future__ import annotations

import os
import threading

import numpy as np
from PIL import Image

from .env_paths import activate_runtime, models_dir

DEFAULT_MODEL_PATH = os.path.join(models_dir(), "scunet_color_real_psnr.onnx")

INPUT_TILE = 256
TILE_OVERLAP = 32
MAX_DIRECT_PIXELS = 6_000_000     # 约 6MP 以内直接分块推理
SMALL_WORK_EDGE = 1600            # 超大图噪声残差的计算尺寸


class Denoiser:
    """懒加载的 SCUNet 降噪器；只有真正点降噪时才加载模型。"""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._session = None
        self._force_cpu = False
        self._lock = threading.Lock()

    def set_force_cpu(self, enabled: bool = True):
        """释放当前会话并强制之后只用 CPU（GPU 推理失败时降级用）。"""
        self._force_cpu = bool(enabled)
        self._session = None

    def available(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        activate_runtime()
        try:
            import onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_session(self):
        if self._session is not None:
            return self._session
        activate_runtime()
        import onnxruntime as ort

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"找不到降噪模型：{self.model_path}\n"
                "请双击「一键启用 AI.bat」自动下载，或下载 scunet_color_real_psnr.onnx"
                "（约 70MB）放到 ai/models/ 目录。"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
        opts.log_severity_level = 3
        cuda_ok = False
        if not self._force_cpu:
            try:
                import torch  # 让 cuBLAS DLL 进入搜索路径
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                pass
        providers = ["CPUExecutionProvider"]
        if cuda_ok and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        try:
            self._session = ort.InferenceSession(self.model_path, opts, providers=providers)
        except Exception:
            self._session = ort.InferenceSession(
                self.model_path, opts, providers=["CPUExecutionProvider"]
            )
        return self._session

    def _infer_tiles(self, arr01: np.ndarray, progress=None) -> np.ndarray:
        """对 0~1 float32 RGB 数组做带羽化的分块推理，返回同尺寸结果。"""
        session = self._get_session()
        h, w = arr01.shape[:2]
        # 补齐到 8 的倍数，避免部分 Swin 实现对尺寸敏感
        pad_b = (8 - h % 8) % 8
        pad_r = (8 - w % 8) % 8
        padded = np.pad(arr01, ((0, pad_b), (0, pad_r), (0, 0)), mode="edge")
        ph, pw = padded.shape[:2]
        step = INPUT_TILE - TILE_OVERLAP
        fade = TILE_OVERLAP // 2

        ys = list(range(0, max(1, ph - INPUT_TILE + 1), step))
        xs = list(range(0, max(1, pw - INPUT_TILE + 1), step))
        if ys[-1] + INPUT_TILE < ph:
            ys.append(ph - INPUT_TILE)
        if xs[-1] + INPUT_TILE < pw:
            xs.append(pw - INPUT_TILE)
        ys, xs = sorted(set(ys)), sorted(set(xs))
        total = len(ys) * len(xs)
        done = 0

        acc = np.zeros((ph, pw, 3), dtype=np.float32)
        weight = np.zeros((ph, pw), dtype=np.float32)
        for y0 in ys:
            y1 = min(y0 + INPUT_TILE, ph)
            for x0 in xs:
                x1 = min(x0 + INPUT_TILE, pw)
                crop = padded[y0:y1, x0:x1]
                tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
                out = session.run(None, {"input": tensor})[0][0]
                patch = np.clip(out.transpose(1, 2, 0), 0.0, 1.0)

                ch, cw = y1 - y0, x1 - x0
                ry = np.ones(ch, dtype=np.float32)
                rx = np.ones(cw, dtype=np.float32)
                if y0 > 0:
                    ry[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
                if y1 < ph:
                    ry[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
                if x0 > 0:
                    rx[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
                if x1 < pw:
                    rx[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
                wmap = ry[:, None] * rx[None, :]

                acc[y0:y1, x0:x1] += patch * wmap[:, :, None]
                weight[y0:y1, x0:x1] += wmap
                done += 1
                if progress:
                    progress(done, total)

        result = acc / np.maximum(weight[:, :, None], 1e-6)
        return result[:h, :w]

    def denoise(self, image: Image.Image, strength: int = 100, progress=None) -> Image.Image:
        """降噪；strength 0~100 决定去噪强度，0 时原样返回。"""
        amount = max(0, min(100, int(strength)))
        base = image.convert("RGB")
        if amount == 0:
            return base.copy()
        w, h = base.size
        src = np.asarray(base, dtype=np.float32) / 255.0

        if w * h <= MAX_DIRECT_PIXELS:
            cleaned = self._infer_tiles(src, progress=progress)
            residual = cleaned - src
        else:
            # 超大图：在小图上求「噪声残差」，再缩放叠回原图，保留原图真实细节
            scale = SMALL_WORK_EDGE / max(w, h)
            sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            small = np.asarray(base.resize((sw, sh), Image.BILINEAR), dtype=np.float32) / 255.0
            small_clean = self._infer_tiles(small, progress=progress)
            residual_small = np.clip(small_clean - small, -0.5, 0.5)
            residual_img = Image.fromarray(
                np.clip((residual_small + 0.5) * 255.0, 0, 255).astype(np.uint8), "RGB"
            ).resize((w, h), Image.BILINEAR)
            residual = (np.asarray(residual_img, dtype=np.float32) / 255.0) - 0.5

        out = np.clip(src + residual * (amount / 100.0), 0.0, 1.0)
        return Image.frombytes("RGB", (w, h), (out * 255.0).astype(np.uint8).tobytes())


_DENOISER = None


def get_denoiser(model_path: str | None = None) -> "Denoiser":
    """返回共享的降噪器实例，复用已加载的 onnxruntime 会话。"""
    global _DENOISER
    if model_path is not None and os.path.abspath(model_path) != os.path.abspath(DEFAULT_MODEL_PATH):
        return Denoiser(model_path)
    if _DENOISER is None:
        _DENOISER = Denoiser(DEFAULT_MODEL_PATH)
    return _DENOISER


def denoise(image: Image.Image, strength: int = 100, progress=None) -> Image.Image:
    """模块级便捷入口，复用同一个会话避免重复加载模型。"""
    return get_denoiser().denoise(image, strength, progress=progress)
