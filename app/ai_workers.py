"""AI 后台推理线程（消除 / 超分 / 扩图）。

从 main_window.py 拆出：worker 只做导入、推理和发信号，不碰任何 Qt 控件；
GPU 推理失败时统一经 ai.fallback 自动降级到 CPU 一次。
"""

from __future__ import annotations

import os
import sys
import time

from PySide6.QtCore import QThread, Signal


def ensure_ai_path():
    """让后台线程能导入项目根目录下的 ai 模块，并启用打包版运行时目录。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from ai.env_paths import activate_runtime
        activate_runtime()
    except Exception:
        pass


class InpaintWorker(QThread):
    """后台跑 LaMa 消除，避免几秒的推理把界面卡死。

    结果通过信号回主线程；worker 内不碰任何 Qt 控件。
    """

    finishedWithImage = Signal(object, float)  # (修复后的 PIL 图, 耗时秒)
    failed = Signal(str)
    notice = Signal(str)  # 例如自动降级到 CPU 的提示

    def __init__(self, image, mask, parent=None):
        super().__init__(parent)
        self._image = image  # 全分辨率 PIL.Image 副本
        self._mask = mask    # 同尺寸 float32 蒙版副本

    def run(self):
        try:
            ensure_ai_path()
            import importlib
            mod = importlib.import_module("ai.inpaint_engine")
            fb = importlib.import_module("ai.fallback")
            engine = getattr(mod, "get_inpainter", mod.Inpainter)()
            t0 = time.perf_counter()
            result, downgraded = fb.run_with_cpu_fallback(
                engine, lambda: engine.inpaint(self._image, self._mask)
            )
            if downgraded:
                self.notice.emit(fb.CPU_NOTICE)
            self.finishedWithImage.emit(result, time.perf_counter() - t0)
        except Exception as e:
            try:
                from ai.fallback import friendly_ai_error
                self.failed.emit(friendly_ai_error(e))
            except Exception:
                self.failed.emit(str(e))


class OutpaintWorker(QThread):
    """后台跑 LaMa 扩图，避免模型加载和推理卡住界面。"""

    finishedWithImage = Signal(object, float)  # (扩展后的 PIL 图, 耗时秒)
    failed = Signal(str)
    notice = Signal(str)

    def __init__(self, image, ratio, parent=None):
        super().__init__(parent)
        self._image = image  # 全分辨率底图副本
        self._ratio = ratio

    def run(self):
        try:
            ensure_ai_path()
            import importlib
            mod = importlib.import_module("ai.outpaint_engine")
            fb = importlib.import_module("ai.fallback")
            engine = getattr(mod, "get_outpainter", mod.Outpainter)()
            t0 = time.perf_counter()
            result, downgraded = fb.run_with_cpu_fallback(
                engine, lambda: engine.outpaint(self._image, self._ratio)
            )
            if downgraded:
                self.notice.emit(fb.CPU_NOTICE)
            self.finishedWithImage.emit(result, time.perf_counter() - t0)
        except Exception as e:
            try:
                from ai.fallback import friendly_ai_error
                self.failed.emit(friendly_ai_error(e))
            except Exception:
                self.failed.emit(str(e))


class DenoiseWorker(QThread):
    """后台跑 SCUNet 降噪并替换底图，避免长时间推理卡住界面。"""

    progressChanged = Signal(int, int)  # (已完成块数, 总块数)
    finishedWithImage = Signal(object, float)  # (降噪后的 PIL 图, 耗时秒)
    failed = Signal(str)
    notice = Signal(str)

    def __init__(self, image, strength, parent=None):
        super().__init__(parent)
        self._image = image
        self._strength = strength

    def run(self):
        try:
            ensure_ai_path()
            import importlib
            mod = importlib.import_module("ai.denoise_engine")
            fb = importlib.import_module("ai.fallback")
            engine = getattr(mod, "get_denoiser", mod.Denoiser)()

            def on_progress(done, total):
                self.progressChanged.emit(done, total)

            t0 = time.perf_counter()
            result, downgraded = fb.run_with_cpu_fallback(
                engine,
                lambda: engine.denoise(self._image, self._strength, progress=on_progress),
            )
            if downgraded:
                self.notice.emit(fb.CPU_NOTICE)
            self.finishedWithImage.emit(result, time.perf_counter() - t0)
        except Exception as e:
            try:
                from ai.fallback import friendly_ai_error
                self.failed.emit(friendly_ai_error(e))
            except Exception:
                self.failed.emit(str(e))


class UpscaleWorker(QThread):
    """后台跑 Real-ESRGAN 超分并保存文件，不让长时间推理卡住界面。"""

    progressChanged = Signal(int, int)  # (已完成块数, 总块数)
    finishedWithFile = Signal(str, float)  # (输出路径, 耗时秒)
    failed = Signal(str)
    notice = Signal(str)

    def __init__(self, image, scale, path, quality, parent=None):
        super().__init__(parent)
        self._image = image      # 已应用全部调整的全分辨率 PIL 图副本
        self._scale = scale
        self._path = path
        self._quality = quality

    def run(self):
        try:
            ensure_ai_path()
            import importlib
            mod = importlib.import_module("ai.upscale_engine")
            fb = importlib.import_module("ai.fallback")

            def on_progress(done, total):
                self.progressChanged.emit(done, total)

            engine = getattr(mod, "get_upscaler", mod.Upscaler)()
            t0 = time.perf_counter()
            result, downgraded = fb.run_with_cpu_fallback(
                engine,
                lambda: engine.upscale(self._image, self._scale, progress=on_progress),
            )
            from engine.image_io import save_image
            save_image(result, self._path, quality=self._quality)
            if downgraded:
                self.notice.emit(fb.CPU_NOTICE)
            self.finishedWithFile.emit(self._path, time.perf_counter() - t0)
        except Exception as e:
            try:
                from ai.fallback import friendly_ai_error
                self.failed.emit(friendly_ai_error(e))
            except Exception:
                self.failed.emit(str(e))


class DepthWorker(QThread):
    """后台估算景深图（镜头模糊用），避免深度模型推理卡住界面。

    先按当前参数对预览底图做几何变换（镜头校正 / Upright），再估计深度，
    这样景深图与最终显示的画面逐像素对齐。
    """

    finishedWithDepth = Signal(object, str, str)  # (深度图 ndarray, 来源 ai/heuristic, 几何签名)
    failed = Signal(str, str)                     # (错误信息, 几何签名)

    def __init__(self, image, lens=None, upright=None, geom_sig="", parent=None):
        super().__init__(parent)
        self._image = image      # 预览底图副本（几何变换前）
        self._lens = lens        # 镜头校正参数或 None
        self._upright = upright  # Upright 参数或 None
        self._geom_sig = geom_sig

    def run(self):
        try:
            ensure_ai_path()
            image = self._image
            if self._lens is not None:
                from engine.lens import apply_lens_correction

                image = apply_lens_correction(image, self._lens)
            if self._upright is not None:
                from engine.upright import apply_upright, has_transform

                if has_transform(self._upright):
                    image = apply_upright(image, self._upright)
            from engine.depth import estimate_depth

            depth, source = estimate_depth(image)
            self.finishedWithDepth.emit(depth, source, self._geom_sig)
        except Exception as e:
            self.failed.emit(str(e), self._geom_sig)


class PreviewRenderWorker(QThread):
    """后台渲染预览图，避免大图调色时整条管线阻塞界面。

    只做人像/调色管线的纯计算：输入是底图、参数、LUT、蒙版层与景深图，
    输出仍交给主线程更新画布；不碰任何 Qt 控件。请求编号用于丢弃过期结果。
    """

    rendered = Signal(int, object)   # (请求编号, 调整后的 PIL 图)
    failed = Signal(int, str)        # (请求编号, 错误信息)

    def __init__(self, request_id, base, params, lut=None, mask_layers=None,
                 depth=None, context=None, parent=None):
        super().__init__(parent)
        self._request_id = int(request_id)
        self._base = base
        self._params = params
        self._lut = lut
        self._mask_layers = mask_layers
        self._depth = depth
        self._context = context

    def run(self):
        try:
            from engine.pipeline import apply_pipeline

            result = apply_pipeline(
                self._base, self._params, lut=self._lut,
                mask_layers=self._mask_layers, depth=self._depth,
                context=self._context,
            )
            self.rendered.emit(self._request_id, result)
        except Exception as e:
            self.failed.emit(self._request_id, str(e))


class DetailRegionWorker(QThread):
    """后台渲染放大检视的高分辨率细节区域（ROI）。

    只对当前视口对应的原图区域做镜头校正 + Upright + 调色，输出全分辨率
    （或按屏幕需求缩放）的局部图；不碰任何 Qt 控件。
    """

    rendered = Signal(int, object, tuple)  # (请求编号, 局部 PIL 图, 原图区域 box)
    failed = Signal(int, str)

    def __init__(self, request_id, full_image, lens, upright, box, scale, params,
                 lut=None, mask_layers=None, context=None, parent=None):
        super().__init__(parent)
        self._request_id = int(request_id)
        self._full = full_image
        self._lens = lens
        self._upright = upright
        self._box = tuple(int(v) for v in box)
        self._scale = float(scale)
        self._params = params
        self._lut = lut
        self._mask_layers = mask_layers
        self._context = context

    def run(self):
        try:
            from engine.pipeline import apply_pipeline
            from engine.roi import apply_geometry_region

            region = apply_geometry_region(
                self._full, self._lens, self._upright, self._box, scale=self._scale
            )
            result = apply_pipeline(
                region, self._params, lut=self._lut,
                mask_layers=self._mask_layers, context=self._context,
            )
            self.rendered.emit(self._request_id, result, self._box)
        except Exception as e:
            self.failed.emit(self._request_id, str(e))
