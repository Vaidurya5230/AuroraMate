"""批量导出后台线程。

把文件夹里的每张照片套用主线程捕获好的参数快照（纯字典，不碰 Qt 控件），
用 engine.pipeline.apply_pipeline 在全分辨率上重算并保存，支持取消。
"""

from __future__ import annotations

import logging
import os

from PySide6.QtCore import QThread, Signal

from engine.image_io import load_rgb, read_exif, save_image
from engine.pipeline import apply_pipeline

log = logging.getLogger(__name__)


class BatchExportWorker(QThread):
    progress = Signal(int, int, str)  # (已完成数, 总数, 当前文件名)
    finishedWithSummary = Signal(int, int, list, bool)  # (成功数, 总数, 失败明细, 是否取消)

    def __init__(self, jobs, params, lut, quality, keep_exif, max_edge,
                 bits=8, parent=None):
        super().__init__(parent)
        self._jobs = list(jobs)  # [(源路径, 输出路径)]
        self._params = params    # 主线程捕获的参数快照
        self._lut = lut          # 已解析的 LUT 对象或 None（只读）
        self._quality = quality
        self._keep_exif = keep_exif
        self._max_edge = max_edge
        self._bits = 16 if int(bits) == 16 else 8
        self._cancel_requested = False

    def cancel(self):
        """请求取消：当前照片处理完后停止（不打断正在保存的文件）。"""
        self._cancel_requested = True
        self.requestInterruption()

    def _is_cancelled(self):
        return self._cancel_requested or self.isInterruptionRequested()

    def run(self):
        total = len(self._jobs)
        ok = 0
        fails = []
        canceled = False
        for index, (src, dst) in enumerate(self._jobs):
            if self._is_cancelled():
                canceled = True
                break
            name = os.path.basename(src)
            self.progress.emit(index, total, name)
            try:
                image = load_rgb(src)
                exif = read_exif(src) if self._keep_exif else b""
                # 批量不套用蒙版：蒙版绑定具体照片，套到别的图上无意义
                result = apply_pipeline(image, self._params, lut=self._lut, mask=None)
                save_image(result, dst, quality=self._quality, exif=exif,
                           max_edge=self._max_edge, bits=self._bits)
                ok += 1
            except Exception as e:
                log.exception("批量导出失败：%s", src)
                fails.append(f"{name}: {e}")
        if self._is_cancelled():
            canceled = True
        done = ok + len(fails)
        self.progress.emit(done, total, "")
        self.finishedWithSummary.emit(ok, total, fails, canceled)
