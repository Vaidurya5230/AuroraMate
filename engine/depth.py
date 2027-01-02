"""单目深度估计（镜头模糊用）。

优先使用可选的 AI 模型 Depth Anything V2 Small（ONNX，约 95 MB，Apache-2.0），
与其它 AI 功能共用 onnxruntime 和 `ai/models` 目录（打包版在
`%LOCALAPPDATA%\\AuroraMate\\ai\\models`）。模型不可用时退回基于局部细节与
构图先验的简易估算，保证没有安装 AI 的用户也能用镜头模糊。

输出约定：float32 二维数组，范围 0~1，**1 = 近、0 = 远**（已按百分位拉伸）。
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

MODEL_NAME = "depth_anything_v2_small.onnx"
INPUT_SIZE = 518          # Depth Anything V2 的输入长边
MULTIPLE = 14             # 输入宽高需为 14 的倍数
INPUT_NAME = "pixel_values"

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_path() -> str:
    """深度模型文件路径（源码版 ai/models，打包版 %LOCALAPPDATA%/AuroraMate/ai/models）。"""
    try:
        from ai.env_paths import models_dir

        return os.path.join(models_dir(), MODEL_NAME)
    except Exception:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "ai", "models", MODEL_NAME)


def ai_available() -> bool:
    """深度模型文件与 onnxruntime 是否都可用。"""
    if not os.path.isfile(model_path()):
        return False
    try:
        from ai.env_paths import activate_runtime

        activate_runtime()
    except Exception:
        pass
    try:
        import onnxruntime  # noqa: F401

        return True
    except Exception:
        return False


def _normalize(raw: np.ndarray) -> np.ndarray:
    """把模型的相对逆深度按 1%~99.5% 百分位拉伸到 0~1（1 = 近）。"""
    raw = np.asarray(raw, dtype=np.float32)
    lo = float(np.percentile(raw, 1.0))
    hi = float(np.percentile(raw, 99.5))
    if hi - lo < 1e-6:
        return np.full(raw.shape, 0.5, dtype=np.float32)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


class DepthEstimator:
    """懒加载的 Depth Anything V2 推理器；首次调用才加载模型。"""

    def __init__(self, path: str | None = None):
        self.model_path = path or model_path()
        self._session = None
        self._input_name = INPUT_NAME
        self._lock = threading.Lock()

    def available(self) -> bool:
        return os.path.isfile(self.model_path) and ai_available()

    def _get_session(self):
        if self._session is None:
            with self._lock:
                if self._session is None:
                    try:
                        from ai.env_paths import activate_runtime

                        activate_runtime()
                    except Exception:
                        pass
                    import onnxruntime as ort

                    options = ort.SessionOptions()
                    options.log_severity_level = 3
                    session = ort.InferenceSession(
                        self.model_path, options, providers=["CPUExecutionProvider"]
                    )
                    self._input_name = session.get_inputs()[0].name
                    self._session = session
        return self._session

    def predict(self, image: Image.Image) -> np.ndarray:
        """预测深度图，返回与原图同尺寸的 float32 数组（0~1，1 = 近）。"""
        rgb = image.convert("RGB")
        width, height = rgb.size
        scale = INPUT_SIZE / float(max(width, height))
        in_w = max(MULTIPLE, int(round(width * scale / MULTIPLE)) * MULTIPLE)
        in_h = max(MULTIPLE, int(round(height * scale / MULTIPLE)) * MULTIPLE)
        in_w = min(in_w, INPUT_SIZE)
        in_h = min(in_h, INPUT_SIZE)
        resized = rgb.resize((in_w, in_h), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - _MEAN) / _STD
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        session = self._get_session()
        outputs = session.run(None, {self._input_name: tensor})
        depth = np.asarray(outputs[0], dtype=np.float32)
        if depth.ndim == 4:
            depth = depth[0, 0]
        elif depth.ndim == 3:
            depth = depth[0]
        depth = _normalize(depth)
        # 先升回原图尺寸（双三次），返回 H×W 的 float32
        out = Image.fromarray(np.ascontiguousarray(depth), "F").resize(
            (width, height), Image.Resampling.BICUBIC
        )
        return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)


_estimator: DepthEstimator | None = None
_estimator_lock = threading.Lock()


def _get_estimator(path: str | None = None) -> DepthEstimator:
    global _estimator
    with _estimator_lock:
        if _estimator is None or (path is not None and _estimator.model_path != path):
            _estimator = DepthEstimator(path)
        return _estimator


def heuristic_depth(image: Image.Image) -> np.ndarray:
    """没有 AI 模型时的简易深度估算（局部细节 + 中心/下方先验）。

    这不是真正的深度：细节多（对焦清楚）的区域、画面中部与下方（常见主体/地面）
    被认为更近，模糊/平坦的远景被认为更远。适合做氛围性的背景虚化。
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    scale = min(1.0, 200.0 / float(max(width, height)))
    if scale < 1.0:
        small = rgb.resize(
            (max(8, int(width * scale)), max(8, int(height * scale))),
            Image.Resampling.BILINEAR,
        )
    else:
        small = rgb
    gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
    sh, sw = gray.shape
    if sh < 4 or sw < 4:
        return np.full((height, width), 0.5, dtype=np.float32)

    # 局部细节强度（梯度幅值），再用降采样-升采样近似大半径平滑
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    energy = np.hypot(gx, gy)
    tiny = Image.fromarray(
        np.clip(energy * 255.0, 0, 255).astype(np.uint8), "L"
    ).resize((max(2, sw // 8), max(2, sh // 8)), Image.Resampling.BOX)
    detail = np.asarray(tiny.resize((sw, sh), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    peak = float(detail.max())
    if peak > 1e-6:
        detail = detail / peak

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    cx, cy = (sw - 1) / 2.0, (sh - 1) / 2.0
    r2 = ((xx - cx) / (0.55 * sw)) ** 2 + ((yy - cy) / (0.55 * sh)) ** 2
    center = np.exp(-r2)
    bottom = yy / max(1.0, float(sh - 1))
    depth = 0.55 * detail + 0.30 * center + 0.15 * bottom
    lo, hi = float(np.percentile(depth, 2.0)), float(np.percentile(depth, 98.0))
    if hi - lo < 1e-6:
        depth = np.full_like(depth, 0.5)
    else:
        depth = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    out = Image.fromarray(np.ascontiguousarray(depth, dtype=np.float32), "F").resize(
        (width, height), Image.Resampling.BICUBIC
    )
    return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)


def estimate_depth(image: Image.Image, use_ai: bool = True):
    """估计深度图，返回 (depth, source)，source 为 "ai" 或 "heuristic"。"""
    if use_ai and ai_available():
        try:
            return _get_estimator().predict(image), "ai"
        except Exception:
            log.exception("AI 深度估计失败，改用简易估算")
    return heuristic_depth(image), "heuristic"
