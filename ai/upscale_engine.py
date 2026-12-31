"""Real-ESRGAN x4plus AI 超分引擎：ONNX Runtime 本地推理，不上传图片。

模型：realesrgan_x4plus.onnx（RRDBNet，4×），输入 [1,3,H,W] float32 RGB 0~1，
输出 [1,3,H*4,W*4] float32（数值可能略微越界，写出前会裁剪）。

大图按 256px 小块推理，块间保留 32px 重叠并羽化融合，避免显存爆炸和接缝。
2× 是在模型 4× 结果上做高质量降采样，不需要第二个模型。
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .env_paths import activate_runtime, models_dir

MODEL_NAME = "realesrgan_x4plus.onnx"
INPUT_TILE = 192       # 每块的有效区域
TILE_OVERLAP = 32      # 相邻块重叠的有效像素
TILE_PAD = 32          # 裁块时四周的上下文，等于重叠宽度
MODEL_SCALE = 4

DEFAULT_MODEL_PATH = os.path.join(models_dir(), MODEL_NAME)


def _resize_float(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """用 PIL 的 F 模式缩放单通道 float32 图，不经过 uint8 量化。"""
    h, w = arr.shape
    im = Image.fromarray(arr, "F").resize((size[1], size[0]), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)


class Upscaler:
    """懒加载的超分器；只有真正点超分时才加载模型。"""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._session = None
        self._input_name = None
        self._using_gpu = False
        self._force_cpu = False

    def set_force_cpu(self, enabled: bool = True):
        """释放当前会话并强制之后只用 CPU（GPU 推理失败时降级用）。"""
        self._force_cpu = bool(enabled)
        self._session = None
        self._input_name = None
        self._using_gpu = False

    def available(self) -> bool:
        """模型文件和 onnxruntime 是否齐全，供界面判断是否禁用按钮。"""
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
                f"找不到超分模型：{self.model_path}\n"
                "请把 realesrgan_x4plus.onnx（约 64MB）放到 ai/models/ 目录。"
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
        # 先 import torch，让 CUDA/cuBLAS 的动态库进入搜索路径；
        # 不这样做时 ORT 会报 cublasLt64_13.dll 缺失并退回 CPU。
        cuda_ok = False
        if not self._force_cpu:
            try:
                import torch
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                pass

        providers = ["CPUExecutionProvider"]
        if cuda_ok and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        try:
            self._session = ort.InferenceSession(self.model_path, opts, providers=providers)
        except Exception:
            # 显卡驱动不匹配时静默退回 CPU，不让用户手动折腾
            self._session = ort.InferenceSession(
                self.model_path, opts, providers=["CPUExecutionProvider"]
            )
        self._input_name = self._session.get_inputs()[0].name
        self._using_gpu = "CUDAExecutionProvider" in self._session.get_providers()
        return self._session

    def _infer_tile(self, crop: np.ndarray, scale: int) -> np.ndarray:
        """crop: [0,1] float32 RGB；返回目标倍率下的 float32 RGB。"""
        session = self._get_session()
        # 模型内部有 pixelshuffle(4)，H/W 必须是 4 的倍数，不足就边缘补齐
        h, w = crop.shape[:2]
        ph = (4 - h % 4) % 4
        pw = (4 - w % 4) % 4
        if ph or pw:
            crop = np.pad(crop, ((0, ph), (0, pw), (0, 0)), mode="edge")
        x = np.transpose(crop, (2, 0, 1))[None].astype(np.float32)
        out = session.run(None, {self._input_name: x})[0][0]
        out = out[:, : h * MODEL_SCALE, : w * MODEL_SCALE]
        if scale != MODEL_SCALE:
            out = np.stack([_resize_float(c, (h * scale, w * scale)) for c in out])
        return np.transpose(out, (1, 2, 0))

    def upscale(self, image: Image.Image, scale: int = 4,
                progress=None) -> Image.Image:
        """把 PIL 图放大 scale 倍，返回同模式 RGB 的新图；原图不变。

        scale 只支持 2 或 4；progress(done, total) 可选，用于界面显示进度。
        """
        if scale not in (2, 4):
            raise ValueError("超分倍率只支持 2× 或 4×")
        src = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w = src.shape[:2]
        if min(h, w) < 4:
            raise ValueError("图片太小，无法超分")

        oh, ow = h * scale, w * scale
        acc = np.zeros((oh, ow, 3), dtype=np.float32)
        weight = np.zeros((oh, ow), dtype=np.float32)

        step = INPUT_TILE - TILE_OVERLAP
        ys = list(range(0, h, step))
        xs = list(range(0, w, step))
        if ys[-1] + INPUT_TILE > h:
            ys[-1] = max(0, h - INPUT_TILE)
        if xs[-1] + INPUT_TILE > w:
            xs[-1] = max(0, w - INPUT_TILE)
        # 去掉重复的起点，保证小图也至少处理一次
        ys = sorted(set(ys))
        xs = sorted(set(xs))
        total = len(ys) * len(xs)
        done = 0

        for y0 in ys:
            y1 = min(y0 + INPUT_TILE, h)
            for x0 in xs:
                x1 = min(x0 + INPUT_TILE, w)
                # 取块时带上下文；贴到画布边界时不再扩展，避免边缘被复制像素污染
                cy0, cy1 = max(0, y0 - TILE_PAD), min(h, y1 + TILE_PAD)
                cx0, cx1 = max(0, x0 - TILE_PAD), min(w, x1 + TILE_PAD)
                crop = src[cy0:cy1, cx0:cx1]
                patch = self._infer_tile(crop, scale)
                ph, pw = patch.shape[:2]

                # 羽化权重：块内部为 1，两侧上下文在 overlap 宽度内渐变；
                # 图像最外圈保持 1，避免边缘因为没人补权重而变暗。
                rx = np.ones(pw, dtype=np.float32)
                ry = np.ones(ph, dtype=np.float32)
                ovx = min(TILE_OVERLAP * scale, pw)
                ovy = min(TILE_OVERLAP * scale, ph)
                if cx0 > 0:
                    rx[:ovx] = np.linspace(0, 1, ovx, dtype=np.float32)
                if cx1 < w:
                    rx[-ovx:] = np.linspace(1, 0, ovx, dtype=np.float32)
                if cy0 > 0:
                    ry[:ovy] = np.linspace(0, 1, ovy, dtype=np.float32)
                if cy1 < h:
                    ry[-ovy:] = np.linspace(1, 0, ovy, dtype=np.float32)
                wmap = ry[:, None] * rx[None, :]

                dy0, dx0 = cy0 * scale, cx0 * scale
                dy_start, dx_start = max(0, dy0), max(0, dx0)
                dy_end, dx_end = min(oh, dy0 + ph), min(ow, dx0 + pw)
                sy, sx = dy_start - dy0, dx_start - dx0
                sh, sw = dy_end - dy_start, dx_end - dx_start
                acc[dy_start:dy_end, dx_start:dx_end] += (
                    patch[sy:sy + sh, sx:sx + sw] * wmap[sy:sy + sh, sx:sx + sw, None]
                )
                weight[dy_start:dy_end, dx_start:dx_end] += wmap[sy:sy + sh, sx:sx + sw]

                done += 1
                if progress is not None:
                    progress(done, total)

        out = acc / np.maximum(weight[..., None], 1e-6)
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out, "RGB")


_SHARED_UPSCALER = None


def get_upscaler(model_path: str | None = None) -> "Upscaler":
    """返回共享的超分器实例，复用已加载的 onnxruntime 会话。"""
    global _SHARED_UPSCALER
    if model_path is not None and os.path.abspath(model_path) != os.path.abspath(DEFAULT_MODEL_PATH):
        return Upscaler(model_path)
    if _SHARED_UPSCALER is None:
        _SHARED_UPSCALER = Upscaler(DEFAULT_MODEL_PATH)
    return _SHARED_UPSCALER


def upscale(image: Image.Image, scale: int = 4, progress=None,
            model_path: str | None = None) -> Image.Image:
    """便捷函数：默认复用共享会话；指定其它模型路径时创建一次性实例。"""
    return get_upscaler(model_path).upscale(image, scale, progress)
