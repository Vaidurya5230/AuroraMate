"""导出与批量导出交互（mixin）。

从 main_window.py 拆出：导出选项对话框、单张导出、另存为、批量导出后台线程
及进度/取消/重名处理。所有 self.* 属性仍由 MainWindow 持有。
"""

from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QSpinBox,
)

from engine.image_io import read_exif, save_image

from .adjust_slider import AdjustSlider
from .export_worker import BatchExportWorker
from .settings import get_last_dir, set_last_dir

log = logging.getLogger(__name__)


class ExportMixin:

    def _ask_export_options(self, path):
        """导出选项对话框。返回 (quality, keep_exif, max_edge) 或 None（取消）。"""
        is_jpeg = path.lower().endswith((".jpg", ".jpeg"))
        dlg = QDialog(self)
        dlg.setWindowTitle("导出设置")
        dlg.setMinimumWidth(320)
        form = QFormLayout(dlg)

        # JPEG 质量：只对 JPEG 有意义
        quality_row = QHBoxLayout()
        quality_slider = AdjustSlider(Qt.Horizontal)
        quality_slider.setRange(50, 95)
        quality_slider.setValue(90)
        quality_label = QLabel("90")
        quality_slider.valueChanged.connect(lambda v: quality_label.setText(str(v)))
        quality_row.addWidget(quality_slider)
        quality_row.addWidget(quality_label)
        form.addRow("JPEG 质量", quality_row)
        if not is_jpeg:
            quality_slider.setEnabled(False)
            quality_label.setEnabled(False)

        # 保留 EXIF
        keep_exif = QCheckBox("保留拍摄信息（EXIF）")
        keep_exif.setChecked(True)
        keep_exif.setEnabled(bool(self._source_path))
        form.addRow("", keep_exif)

        # 长边限制
        max_edge = QSpinBox()
        max_edge.setRange(0, 20000)
        max_edge.setValue(0)
        max_edge.setSpecialValueText("不缩放（原尺寸）")
        max_edge.setSuffix(" px")
        form.addRow("长边不超过", max_edge)

        hint = QLabel("原图按原始尺寸重算，预览编辑不会损失画质。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        form.addRow(hint)

        # 位深：16 位仅 PNG / TIFF 生效，JPEG 始终 8 位
        bits_combo = QComboBox()
        bits_combo.addItem("8 位（通用）", 8)
        bits_combo.addItem("16 位（PNG / TIFF，给后期留空间）", 16)
        bits_combo.setToolTip("16 位仅对 PNG / TIFF 生效；JPEG 始终为 8 位。")
        form.addRow("位深", bits_combo)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        if dlg.exec() != QDialog.Accepted:
            return None
        return (quality_slider.value(), keep_exif.isChecked(), max_edge.value(),
                int(bits_combo.currentData()))

    def _full_mask_for(self, base):
        """把当前蒙版（预览尺寸）放大到给定图的尺寸；没有蒙版返回 None。"""
        mask = self._active_mask_array()
        if mask is None:
            return None
        return self._resize_mask(mask, base.size)

    def _export_one(self, full_image, path, quality=90, keep_exif=False,
                    max_edge=0, exif=None, mask=None, bits=8, mask_layers=None):
        """把当前调整套用到一张全分辨率图并导出。单张/批量共用。"""
        full_result = self._apply_adjustments(
            full_image, mask=mask, mask_layers=mask_layers
        )
        save_image(full_result, path, quality=quality,
                   exif=exif if keep_exif else b"", max_edge=max_edge, bits=bits)

    def _save_image(self):
        """另存为导出；成功返回 True（关闭窗口前保存时用来判断是否继续退出）。"""
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片。")
            return False
        start_dir = get_last_dir()
        default_name = ""
        if self._source_path:
            stem = os.path.splitext(os.path.basename(self._source_path))[0]
            default_name = stem + "_aurora.jpg"
        initial = os.path.join(start_dir, default_name) if start_dir and default_name else (
            start_dir or ""
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "另存为", initial,
            "JPEG 图片 (*.jpg);;PNG 图片 (*.png);;TIFF 图片 (*.tif *.tiff)"
        )
        if not path:
            return False
        if not os.path.splitext(path)[1]:
            path += ".jpg"
        options = self._ask_export_options(path)
        if options is None:
            return False
        quality, keep_exif, max_edge, bits = options
        try:
            self.statusBar().showMessage("正在按原始尺寸输出，请稍候...")
            QApplication.processEvents()
            exif = read_exif(self._source_path) if (self._source_path and keep_exif) else b""
            self._export_one(
                self._original_full, path, quality, keep_exif, max_edge, exif,
                bits=bits,
                mask_layers=self._full_mask_layers_for(self._original_full),
            )
        except Exception as e:
            log.exception("导出失败：%s", path)
            QMessageBox.warning(self, "保存失败", f"无法保存：\n{e}")
            return False
        fw, fh = self._original_full.size
        self.statusBar().showMessage(f"已导出到：{path}（原图 {fw} × {fh}）")
        # 导出也记为一步历史（图像状态未变，用 force 强制记录这条动作）
        self._snapshot(f"导出到 {path}", force=True)
        self._dirty = False
        set_last_dir(path)
        return True

    def _batch_export(self):
        """批量导出：把当前调整参数套用到文件夹里的所有照片（后台线程，可取消）。"""
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片并设置好调整参数。")
            return
        if getattr(self, "_batch_worker", None) is not None:
            QMessageBox.information(self, "批量导出", "上一批导出还在进行中，请稍候或先取消。")
            return
        src_dir = QFileDialog.getExistingDirectory(
            self, "选择要处理的照片文件夹", get_last_dir()
        )
        if not src_dir:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "选择导出到哪个文件夹", src_dir or get_last_dir()
        )
        if not out_dir:
            return
        set_last_dir(src_dir)
        if os.path.abspath(src_dir) == os.path.abspath(out_dir):
            QMessageBox.warning(self, "提示", "输出文件夹不能和源文件夹相同，避免覆盖原图。")
            return

        # 导出选项（沿用单张的对话框，长边限制同样生效）
        dummy = os.path.join(out_dir, "batch.jpg")
        options = self._ask_export_options(dummy)
        if options is None:
            return
        quality, keep_exif, max_edge, bits = options

        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
        files = [
            os.path.join(src_dir, f) for f in sorted(os.listdir(src_dir))
            if f.lower().endswith(exts)
        ]
        if not files:
            QMessageBox.information(self, "批量导出", "这个文件夹里没有找到可处理的图片。")
            return

        jobs = []
        for src in files:
            stem, ext = os.path.splitext(os.path.basename(src))
            jobs.append([src, os.path.join(out_dir, f"{stem}_aurora{ext.lower()}")])

        # 目标文件已存在时让用户选择：覆盖 / 自动加序号 / 取消
        existing = [dst for _src, dst in jobs if os.path.exists(dst)]
        if existing:
            box = QMessageBox(self)
            box.setWindowTitle("批量导出")
            box.setIcon(QMessageBox.Question)
            box.setText(
                f"输出文件夹里已有 {len(existing)} 个同名文件（例如"
                f"「{os.path.basename(existing[0])}」）。\n\n要覆盖它们，还是自动加序号？"
            )
            overwrite_btn = box.addButton("覆盖已有文件", QMessageBox.DestructiveRole)
            rename_btn = box.addButton("自动加序号", QMessageBox.AcceptRole)
            cancel_btn = box.addButton("取消", QMessageBox.RejectRole)
            box.setDefaultButton(rename_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is cancel_btn:
                return
            if clicked is rename_btn:
                used = set()
                for job in jobs:
                    job[1] = self._unique_path(job[1], used)
                    used.add(os.path.normcase(job[1]))

        params = self._current_render_params()
        lut = self._get_lut(self._filter_name) if self._filter_name else None
        worker = BatchExportWorker(jobs, params, lut, quality, keep_exif, max_edge,
                                   bits, self)
        progress = QProgressDialog("正在批量导出...", "取消", 0, len(jobs), self)
        progress.setWindowTitle("批量导出")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.canceled.connect(self._on_batch_cancel_clicked)
        worker.progress.connect(self._on_batch_progress)
        worker.finishedWithSummary.connect(self._on_batch_finished)
        self._batch_worker = worker
        self._batch_progress = progress
        progress.show()
        worker.start()

    @staticmethod
    def _unique_path(path, taken=None):
        """给重名输出文件找一个未占用的带序号路径：xxx_aurora_1.jpg、_2..."""
        taken = taken or set()
        directory, name = os.path.dirname(path), os.path.basename(path)
        stem, ext = os.path.splitext(name)
        candidate = path
        index = 1
        while os.path.exists(candidate) or os.path.normcase(candidate) in taken:
            candidate = os.path.join(directory, f"{stem}_{index}{ext}")
            index += 1
        return candidate

    def _on_batch_cancel_clicked(self):
        worker = getattr(self, "_batch_worker", None)
        progress = getattr(self, "_batch_progress", None)
        if worker is not None:
            worker.cancel()
        if progress is not None:
            progress.setLabelText("正在取消，等待当前照片处理完...")

    def _on_batch_progress(self, done, total, name):
        progress = getattr(self, "_batch_progress", None)
        if progress is None:
            return
        progress.setValue(done)
        if name:
            progress.setLabelText(f"正在导出 {name}（{done + 1}/{total}）...")
        self.statusBar().showMessage(f"批量导出中：已完成 {done}/{total} 张...")

    def _on_batch_finished(self, ok_count, total, fail_list, canceled):
        worker = getattr(self, "_batch_worker", None)
        self._batch_worker = None
        if worker is not None:
            worker.deleteLater()
        progress = getattr(self, "_batch_progress", None)
        self._batch_progress = None
        if progress is not None:
            progress.close()
            progress.deleteLater()

        if canceled:
            msg = f"批量导出已取消：已完成 {ok_count} 张，失败 {len(fail_list)} 张。"
        else:
            msg = f"批量导出完成：成功 {ok_count} 张，失败 {len(fail_list)} 张。"
        if fail_list:
            msg += "\n\n失败明细：\n" + "\n".join(fail_list[:10])
            if len(fail_list) > 10:
                msg += f"\n……还有 {len(fail_list) - 10} 个"
        QMessageBox.information(self, "批量导出", msg)
        self.statusBar().showMessage(msg.splitlines()[0])
