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
