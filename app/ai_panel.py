"""右侧「AI 功能」分页与 AI 消除/超分/扩图的界面交互。

以 mixin 形式从 main_window.py 拆出：所有 self.* 属性仍由 MainWindow 持有，
因此原有的历史、渲染、导出和单元测试接口都保持不变。
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from engine.preview import make_preview

from .adjust_slider import AdjustSlider
from .ai_installer import AIInstallWorker
from .mask_layers import MaskLayer
from .ai_workers import (
    DenoiseWorker,
    InpaintWorker,
    OutpaintWorker,
    UpscaleWorker,
    ensure_ai_path,
)


class AIPanelMixin:
    # ---------- 初始化 ----------

    def _init_ai_state(self):
        """检查可选 AI 依赖/模型是否齐全，建立后台线程状态。"""
        ensure_ai_path()

        # AI 消除 / 超分 / 扩图 / 降噪：后台推理线程 + 可用性检查
        # （打包版默认不带模型和 onnxruntime，保持 AI 模块可选）
        self._inpaint_worker = None
        self._inpaint_source_id = None  # 发起消除时的底图 id，换图后丢弃过期结果
        self._upscale_worker = None
        self._outpaint_worker = None
        self._outpaint_source_id = None
        self._outpaint_pad = (0, 0)
        self._outpaint_ratio = 0.2
        self._outpaint_mask_full = None
        self._outpaint_layers = None  # 扩图前的全部蒙版层（含局部参数）
        self._denoise_worker = None
        self._denoise_source_id = None
        self._ai_notice = ""  # GPU 自动降级等提示，完成后并入状态栏

        # 一键安装：子进程（源码版）或后台下载线程（打包版）与轮询定时器
        self._ai_install_proc = None
        self._ai_install_timer = None
        self._ai_install_worker = None

        self._refresh_ai_availability()

    def _refresh_ai_availability(self):
        """重新探测四个 AI 模块的 onnxruntime 与模型文件是否齐全。"""
        ensure_ai_path()
        probes = (
            ("_inpaint_available", "ai.inpaint_engine", "Inpainter"),
            ("_upscale_available", "ai.upscale_engine", "Upscaler"),
            ("_outpaint_available", "ai.outpaint_engine", "Outpainter"),
            ("_denoise_available", "ai.denoise_engine", "Denoiser"),
        )
        for attr, module_name, cls_name in probes:
            try:
                mod = importlib.import_module(module_name)
                setattr(self, attr, bool(getattr(mod, cls_name)().available()))
            except Exception:
                setattr(self, attr, False)

    # ---------- 页面 ----------

    def _build_ai_page(self):
        """构建右侧「AI 功能」分页并加入 _tabs。"""
        ai_page = QWidget()
        ai_layout = QVBoxLayout(ai_page)

        env_group = QGroupBox("AI 运行环境")
        self._ai_env_group = env_group
        env_layout = QVBoxLayout(env_group)
        env_desc = QLabel(
            "消除、超分、扩图、降噪共用同一套推理依赖与模型，可在此一键安装；"
            "打包版使用 CPU 版 onnxruntime（本机推理，不联网），"
            "AI 选区（SAM / 一键天空人物）需要源码版。"
        )
        env_desc.setWordWrap(True)
        env_layout.addWidget(env_desc)
        self._ai_env_status = QLabel("")
        self._ai_env_status.setWordWrap(True)
        self._ai_env_status.setStyleSheet("color: #888;")
        env_layout.addWidget(self._ai_env_status)
        self._ai_progress = QProgressBar()
        self._ai_progress.setRange(0, 100)
        self._ai_progress.setValue(0)
        self._ai_progress.setTextVisible(True)
        self._ai_progress.setVisible(False)
        env_layout.addWidget(self._ai_progress)
        self._ai_install_button = QPushButton("一键安装 AI 功能")
        self._ai_install_button.clicked.connect(self._on_ai_install)
        env_layout.addWidget(self._ai_install_button)
        self._ai_cancel_button = QPushButton("取消安装")
        self._ai_cancel_button.clicked.connect(self._on_ai_cancel_clicked)
        self._ai_cancel_button.setVisible(False)
        env_layout.addWidget(self._ai_cancel_button)
        env_hint = QLabel(
            "会下载推理依赖与四个模型（约 440 MB），支持断点续传（取消或断网后"
            "再点一次从断点继续），完成后自动校验并重新检测。"
        )
        env_hint.setWordWrap(True)
        env_layout.addWidget(env_hint)
        ai_layout.addWidget(env_group)

        sr_group = QGroupBox("AI 超分辨率")
        sr_layout = QVBoxLayout(sr_group)
        sr_desc = QLabel(
            "把当前调整后的画面按原尺寸放大，推理只在本机进行，不上传图片。"
            "超分是智能补细节，不能还原真实丢失的内容。"
        )
        sr_desc.setWordWrap(True)
        sr_layout.addWidget(sr_desc)
        self._upscale_status = QLabel("")
        self._upscale_status.setWordWrap(True)
        self._upscale_status.setStyleSheet("color: #888;")
        sr_layout.addWidget(self._upscale_status)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("放大倍率"))
        self._upscale_choice = QComboBox()
        self._upscale_choice.addItem("2×（适合屏幕查看）", 2)
        self._upscale_choice.addItem("4×（适合打印 / 裁切）", 4)
        self._upscale_choice.setCurrentIndex(1)
        scale_row.addWidget(self._upscale_choice, stretch=1)
        sr_layout.addLayout(scale_row)

        self._upscale_button = QPushButton("AI 超分导出...")
        self._upscale_button.clicked.connect(self._on_ai_upscale)
        sr_layout.addWidget(self._upscale_button)
        sr_hint = QLabel(
            "导出的是新文件，不会改动当前编辑；大图分块处理，可能需要十几秒。"
        )
        sr_hint.setWordWrap(True)
        sr_layout.addWidget(sr_hint)
        ai_layout.addWidget(sr_group)

        outpaint_group = QGroupBox("AI 扩图 · LaMa")
        self._outpaint_group = outpaint_group
        outpaint_layout = QVBoxLayout(outpaint_group)
        outpaint_desc = QLabel(
            "把画布四周向外扩展，模型补全新区域；原图内容保留不变，"
            "推理只在本机进行。"
        )
        outpaint_desc.setWordWrap(True)
        outpaint_layout.addWidget(outpaint_desc)
        self._outpaint_status = QLabel("")
        self._outpaint_status.setWordWrap(True)
        self._outpaint_status.setStyleSheet("color: #888;")
        outpaint_layout.addWidget(self._outpaint_status)

        pad_row = QHBoxLayout()
        pad_row.addWidget(QLabel("四周各扩展"))
        self._outpaint_choice = QComboBox()
        self._outpaint_choice.addItem("10%（小幅）", 0.1)
        self._outpaint_choice.addItem("20%（推荐）", 0.2)
        self._outpaint_choice.addItem("30%（大幅）", 0.3)
        self._outpaint_choice.setCurrentIndex(1)
        pad_row.addWidget(self._outpaint_choice, stretch=1)
        outpaint_layout.addLayout(pad_row)

        self._outpaint_button = QPushButton("AI 扩图")
        self._outpaint_button.clicked.connect(self._on_ai_outpaint)
        outpaint_layout.addWidget(self._outpaint_button)
        outpaint_hint = QLabel(
            "扩图会增大画布并成为新底图，可 Ctrl+Z 撤销；"
            "大幅扩展的边缘细节由模型推测。"
        )
        outpaint_hint.setWordWrap(True)
        outpaint_layout.addWidget(outpaint_hint)
        ai_layout.addWidget(outpaint_group)

        denoise_group = QGroupBox("AI 降噪 · SCUNet")
        denoise_layout = QVBoxLayout(denoise_group)
        denoise_desc = QLabel(
            "用 SCUNet 去除高 ISO 噪点与颗粒，尽量保留真实纹理；"
            "推理只在本机进行，不上传图片。"
        )
        denoise_desc.setWordWrap(True)
        denoise_layout.addWidget(denoise_desc)
        self._denoise_status = QLabel("")
        self._denoise_status.setWordWrap(True)
        self._denoise_status.setStyleSheet("color: #888;")
        denoise_layout.addWidget(self._denoise_status)

        strength_row = QHBoxLayout()
        strength_row.addWidget(QLabel("降噪强度"))
        self._denoise_strength = AdjustSlider(Qt.Horizontal)
        self._denoise_strength.setRange(0, 100)
        self._denoise_strength.setValue(0)
        self._denoise_strength_label = QLabel("0%（未启用）")
        self._denoise_strength.valueChanged.connect(
            lambda v: self._denoise_strength_label.setText(
                "0%（未启用）" if v == 0 else f"{v}%"
            )
        )
        strength_row.addWidget(self._denoise_strength)
        strength_row.addWidget(self._denoise_strength_label)
        denoise_layout.addLayout(strength_row)

        self._denoise_button = QPushButton("AI 降噪")
        self._denoise_button.clicked.connect(self._on_ai_denoise)
        denoise_layout.addWidget(self._denoise_button)
        denoise_hint = QLabel(
            "降噪结果成为新底图并记入历史，可 Ctrl+Z 撤销；"
            "超大图会在缩小图上求噪声残差再叠回，保留原图细节。"
        )
        denoise_hint.setWordWrap(True)
        denoise_layout.addWidget(denoise_hint)
        ai_layout.addWidget(denoise_group)
        ai_layout.addStretch()

        self._tabs.addTab(ai_page, "AI 功能")
        self._refresh_ai_controls()
        self._update_ai_env_status()
        self._update_denoise_controls()
        return ai_page

    # ---------- 一键安装 ----------

    def _update_ai_env_status(self):
        """在「AI 运行环境」框里汇总四个模块的就绪情况。"""
        label = getattr(self, "_ai_env_status", None)
        if label is None:
            return
        if (getattr(self, "_ai_install_proc", None) is not None
                or getattr(self, "_ai_install_worker", None) is not None):
            return  # 安装中，保留进行中的提示
        items = (
            ("AI 消除", self._inpaint_available),
            ("AI 超分", self._upscale_available),
            ("AI 扩图", self._outpaint_available),
            ("AI 降噪", self._denoise_available),
        )
        ready = [name for name, ok in items if ok]
        missing = [name for name, ok in items if not ok]
        if not missing:
            label.setText(f"已就绪 {len(ready)}/4：{ '、'.join(ready) }（本机推理，不联网）。")
        elif ready:
            label.setText(
                f"已就绪 {len(ready)}/4：{'、'.join(ready)}；"
                f"未就绪：{'、'.join(missing)}。"
            )
        else:
            label.setText("尚未安装：四个 AI 功能都缺少推理依赖或模型。")

    def _on_ai_install(self):
        """点击「一键安装 AI 功能」。

        打包版没有 Python 环境，改为软件内后台下载 onnxruntime 与模型；
        源码版在新的命令行窗口运行 tools/setup_ai.py。
        """
        if (getattr(self, "_ai_install_proc", None) is not None
                or getattr(self, "_ai_install_worker", None) is not None):
            return
        if getattr(sys, "frozen", False):
            self._start_frozen_ai_install()
            return
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(root, "tools", "setup_ai.py")
        if not os.path.isfile(script):
            QMessageBox.information(
                self, "一键安装 AI 功能",
                "找不到安装脚本 tools/setup_ai.py。\n"
                "请确认项目文件完整，或双击项目根目录的「一键启用 AI.bat」。",
            )
            return
        py = os.path.join(root, ".venv", "Scripts", "python.exe")
        if not os.path.isfile(py):
            py = shutil.which("python") or shutil.which("py")
        if not py:
            QMessageBox.warning(
                self, "一键安装 AI 功能",
                "找不到可用的 Python 解释器，请先双击项目根目录的「一键启用 AI.bat」。",
            )
            return
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        try:
            proc = subprocess.Popen([py, script], cwd=root, creationflags=flags)
        except Exception as e:
            QMessageBox.warning(self, "一键安装 AI 功能", f"无法启动安装脚本：\n{e}")
            return
        self._ai_install_proc = proc
        self._ai_install_button.setEnabled(False)
        self._ai_install_button.setText("正在安装 AI 功能...")
        self._ai_env_status.setText(
            "正在安装：请在弹出的命令行窗口查看进度，完成后会自动重新检测。"
        )
        self.statusBar().showMessage("AI 功能安装中：依赖和模型总大小约 440 MB...")
        timer = QTimer(self)
        timer.setInterval(1500)
        timer.timeout.connect(self._poll_ai_install)
        self._ai_install_timer = timer
        timer.start()

    def _poll_ai_install(self):
        """轮询安装进程；结束后刷新各 AI 模块状态并提示结果。"""
        proc = getattr(self, "_ai_install_proc", None)
        if proc is None or proc.poll() is None:
            return
        code = proc.returncode
        self._ai_install_proc = None
        timer = getattr(self, "_ai_install_timer", None)
        if timer is not None:
            timer.stop()
            timer.deleteLater()
            self._ai_install_timer = None
        self._refresh_ai_availability()
        self._update_ai_env_status()
        self._refresh_ai_controls()
        self._ai_install_button.setText("一键安装 AI 功能")
        self._ai_install_button.setEnabled(True)
        all_ready = (
            self._inpaint_available and self._upscale_available
            and self._outpaint_available and self._denoise_available
        )
        if all_ready:
            self.statusBar().showMessage("AI 功能已安装就绪。")
            QMessageBox.information(
                self, "一键安装 AI 功能", "AI 功能已全部就绪，可以直接使用。"
            )
        else:
            self.statusBar().showMessage("AI 安装未全部完成，可再次点击按钮重试。")
            QMessageBox.warning(
                self, "一键安装 AI 功能",
                f"安装脚本已结束（退出码 {code}），但仍有功能未就绪。\n"
                "请查看命令行窗口的输出，检查网络后可再点一次按钮重试。",
            )

    # ---------- 打包版：软件内安装 ----------

    def _start_frozen_ai_install(self):
        """打包版一键安装：后台线程下载 onnxruntime 与四个模型。"""
        if self._ai_install_proc is not None or self._ai_install_worker is not None:
            return
        worker = AIInstallWorker(self)
        worker.progressChanged.connect(self._on_ai_install_progress)
        worker.finishedWithResult.connect(self._on_ai_install_finished)
        worker.cancelled.connect(self._on_ai_install_cancelled)
        self._ai_install_worker = worker
        self._ai_install_button.setEnabled(False)
        self._ai_install_button.setText("正在安装 AI 功能...")
        self._ai_progress.setValue(0)
        self._ai_progress.setVisible(True)
        self._ai_cancel_button.setEnabled(True)
        self._ai_cancel_button.setText("取消安装")
        self._ai_cancel_button.setVisible(True)
        self._ai_env_status.setText("准备下载 onnxruntime 与模型（约 440 MB）...")
        self.statusBar().showMessage("AI 功能安装中：约 440 MB，请保持网络连接...")
        worker.start()

    def _on_ai_cancel_clicked(self):
        worker = getattr(self, "_ai_install_worker", None)
        if worker is None:
            return
        worker.cancel()
        self._ai_cancel_button.setEnabled(False)
        self._ai_cancel_button.setText("正在取消...")
        self._ai_env_status.setText("正在取消安装，等待当前下载块结束...")

    def _reset_ai_install_ui(self):
        """安装结束/取消/失败后把进度条与取消按钮收起，恢复主按钮。"""
        self._ai_progress.setVisible(False)
        self._ai_progress.setValue(0)
        self._ai_cancel_button.setVisible(False)
        self._ai_cancel_button.setEnabled(True)
        self._ai_cancel_button.setText("取消安装")
        self._ai_install_button.setText("一键安装 AI 功能")
        self._ai_install_button.setEnabled(True)

    def _on_ai_install_progress(self, percent, message):
        if self._ai_install_worker is None:
            return
        self._ai_progress.setValue(int(percent))
        self._ai_env_status.setText(f"正在安装（{percent}%）：{message}")
        self.statusBar().showMessage(f"AI 功能安装中（{percent}%）：{message}")

    def _on_ai_install_cancelled(self):
        worker = self._ai_install_worker
        self._ai_install_worker = None
        if worker is not None:
            worker.deleteLater()
        self._reset_ai_install_ui()
        self._refresh_ai_availability()
        self._refresh_ai_controls()
        self._update_ai_env_status()
        msg = "已取消 AI 功能安装，已下载的部分会保留，下次点击从断点继续。"
        self.statusBar().showMessage(msg)

    def _on_ai_install_finished(self, ok, message):
        worker = self._ai_install_worker
        self._ai_install_worker = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_ai_availability()
        self._refresh_ai_controls()
        self._reset_ai_install_ui()
        all_ready = (
            self._inpaint_available and self._upscale_available
            and self._outpaint_available and self._denoise_available
        )
        if ok and all_ready:
            self._update_ai_env_status()
            self.statusBar().showMessage("AI 功能已安装就绪。")
            QMessageBox.information(self, "一键安装 AI 功能", message)
        else:
            self._update_ai_env_status()
            text = message if not ok else "安装已完成，但仍有部分功能未就绪，请再次点击按钮重试。"
            self.statusBar().showMessage("AI 安装未全部完成，可再次点击按钮重试。")
            QMessageBox.warning(self, "一键安装 AI 功能", text)

    # ---------- AI 消除 ----------

    def _on_ai_inpaint(self):
        """把当前蒙版区域交给 LaMa 修复；后台线程推理，完成后替换底图并入历史。"""
        if self._original_full is None or self._inpaint_worker is not None:
            return
        mask = self._full_mask_for(self._original_full)
        if mask is None or not np.any(mask > 0.5):
            QMessageBox.information(
                self, "AI 消除", "请先用 AI 选区或画笔圈出要擦掉的区域。"
            )
            return
        try:
            ensure_ai_path()
            mod = importlib.import_module("ai.inpaint_engine")
            if not mod.Inpainter().available():
                QMessageBox.information(
                    self, "AI 消除",
                    "缺少模型或推理依赖。请点击右侧「AI 功能」页顶部的「一键安装 AI 功能」；\n"
                    "或手动安装 onnxruntime 并把 lama_fp32.onnx（约 199MB）放到 ai/models/ 目录。",
                )
                return
        except Exception as e:
            QMessageBox.warning(self, "AI 消除不可用", str(e))
            return

        self._inpaint_source_id = id(self._original_full)
        self._ai_notice = ""
        worker = InpaintWorker(self._original_full.copy(), mask.copy(), self)
        worker.finishedWithImage.connect(self._on_ai_inpaint_finished)
        worker.failed.connect(self._on_ai_inpaint_failed)
        worker.notice.connect(self._on_ai_notice)
        self._inpaint_worker = worker
        self._inpaint_button.setEnabled(False)
        self.statusBar().showMessage("AI 正在消除选中区域（首次加载模型会慢一些）...")
        worker.start()

    def _on_ai_inpaint_finished(self, image, elapsed):
        worker = self._inpaint_worker
        self._inpaint_worker = None
        if worker is not None:
            worker.deleteLater()

        # 推理期间用户可能换图/裁剪/撤销，过期结果不能覆盖新图
        if id(self._original_full) != self._inpaint_source_id:
            self._inpaint_button.setEnabled(self._inpaint_available)
            self.statusBar().showMessage("图片已变化，本次 AI 消除结果已丢弃。")
            return

        self._original_full = image
        self._original = make_preview(image)
        self._original_fast = make_preview(image, max_edge=700)
        self._invalidate_depth_state(clear_focus=False)  # 画面内容变了，景深需重算
        self._reset_clone_state(clear_source=False)
        self._clear_all_masks()
        self._ai_image_id = None
        self._render()
        self._snapshot(f"AI 消除 · {elapsed:.1f} 秒", force=True)
        self._inpaint_button.setEnabled(self._inpaint_available)
        self._ai_status(
            f"AI 消除完成，耗时 {elapsed:.1f} 秒（可 Ctrl+Z 撤销）"
        )

    def _on_ai_inpaint_failed(self, message):
        worker = self._inpaint_worker
        self._inpaint_worker = None
        if worker is not None:
            worker.deleteLater()
        self._inpaint_button.setEnabled(self._inpaint_available)
        QMessageBox.warning(self, "AI 消除失败", message)
        self.statusBar().showMessage(f"AI 消除失败：{message}")

    def _on_ai_notice(self, message):
        self._ai_notice = message

    def _ai_status(self, message):
        """把自动降级等提示并入最终状态栏消息，避免被完成消息覆盖。"""
        notice = self._ai_notice
        self._ai_notice = ""
        self.statusBar().showMessage(f"{message}｜{notice}" if notice else message)

    # ---------- AI 超分 ----------

    def _update_upscale_controls(self):
        """模型/图片/线程状态任一不满足时禁用按钮，AI 模块保持可选。"""
        button = getattr(self, "_upscale_button", None)
        if button is not None:
            button.setEnabled(
                self._upscale_available
                and self._original_full is not None
                and self._upscale_worker is None
                and self._outpaint_worker is None
                and self._denoise_worker is None
            )
        status = getattr(self, "_upscale_status", None)
        if status is None:
            return
        if self._upscale_available:
            status.setText("模型已就绪：Real-ESRGAN（本机推理，不联网）。")
        else:
            status.setText(
                "尚未启用：点击上方「一键安装 AI 功能」自动配置，或手动安装 onnxruntime"
                "并把 realesrgan_x4plus.onnx（约 64MB）放到 ai/models/ 目录。"
            )

    def _on_ai_upscale(self):
        if (not self._upscale_available or self._original_full is None
                or self._upscale_worker is not None):
            return
        scale = int(self._upscale_choice.currentData() or 4)
        path, _ = QFileDialog.getSaveFileName(
            self, "AI 超分导出", "", "PNG 图片 (*.png);;JPEG 图片 (*.jpg)"
        )
        if not path:
            return
        try:
            # 超分针对的是已经调好色的全分辨率图，不是原始底图
            full = self._apply_adjustments(
                self._original_full,
                mask_layers=self._full_mask_layers_for(self._original_full),
            )
        except Exception as e:
            QMessageBox.warning(self, "AI 超分失败", f"生成待超分图像时出错：\n{e}")
            return

        self._ai_notice = ""
        worker = UpscaleWorker(full.copy(), scale, path, 95, self)
        worker.progressChanged.connect(self._on_upscale_progress)
        worker.finishedWithFile.connect(self._on_ai_upscale_finished)
        worker.failed.connect(self._on_ai_upscale_failed)
        worker.notice.connect(self._on_ai_notice)
        self._upscale_worker = worker
        self._refresh_ai_controls()
        self.statusBar().showMessage("AI 超分中（首次加载模型会慢一些）...")
        worker.start()

    def _on_upscale_progress(self, done, total):
        self.statusBar().showMessage(f"AI 超分中：{done}/{total} 块...")

    def _on_ai_upscale_finished(self, path, elapsed):
        worker = self._upscale_worker
        self._upscale_worker = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_ai_controls()
        self._snapshot(f"AI 超分导出 {os.path.basename(path)}", force=True)
        self._ai_status(f"已导出超分图：{path}（耗时 {elapsed:.1f} 秒）")

    def _on_ai_upscale_failed(self, message):
        worker = self._upscale_worker
        self._upscale_worker = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_ai_controls()
        QMessageBox.warning(self, "AI 超分失败", message)
        self.statusBar().showMessage(f"AI 超分失败：{message}")

    # ---------- AI 扩图 ----------

    def _update_outpaint_controls(self):
        """模型/图片/线程状态任一不满足时禁用按钮，AI 模块保持可选。"""
        button = getattr(self, "_outpaint_button", None)
        if button is not None:
            button.setEnabled(
                self._outpaint_available
                and self._original_full is not None
                and self._outpaint_worker is None
                and self._upscale_worker is None
                and self._denoise_worker is None
            )
        status = getattr(self, "_outpaint_status", None)
        if status is None:
            return
        if self._outpaint_available:
            status.setText(
                "模型已就绪：与 AI 消除共用 LaMa 模型（本机推理）。"
            )
        else:
            status.setText(
                "尚未启用：点击上方「一键安装 AI 功能」自动配置，或手动安装 onnxruntime"
                "并把 lama_fp32.onnx（约 199MB）放到 ai/models/ 目录。"
            )

    def _on_ai_outpaint(self):
        if (not self._outpaint_available or self._original_full is None
                or self._outpaint_worker is not None
                or self._upscale_worker is not None):
            return
        try:
            ensure_ai_path()
            mod = importlib.import_module("ai.outpaint_engine")
            if not mod.Outpainter().available():
                self._update_outpaint_controls()
                QMessageBox.information(
                    self, "AI 扩图",
                    "缺少模型或推理依赖。请点击右侧「AI 功能」页顶部的「一键安装 AI 功能」；\n"
                    "或手动安装 onnxruntime 并把 lama_fp32.onnx（约 199MB）放到 ai/models/ 目录。",
                )
                return
        except Exception as e:
            QMessageBox.warning(self, "AI 扩图不可用", str(e))
            return

        ratio = float(self._outpaint_choice.currentData() or 0.2)
        try:
            pad_x, pad_y = mod.expand_padding(
                self._original_full.width, self._original_full.height, ratio
            )
        except Exception as e:
            QMessageBox.warning(self, "AI 扩图失败", str(e))
            return

        full_mask = self._full_mask_for(self._original_full)
        self._outpaint_source_id = id(self._original_full)
        self._outpaint_pad = (pad_x, pad_y)
        self._outpaint_ratio = ratio
        self._outpaint_mask_full = (
            None if full_mask is None else mod.pad_mask(full_mask, pad_x, pad_y)
        )
        # 多蒙版：记录每一层扩图后的全分辨率蒙版，完成后同步扩展
        stored_layers = []
        for layer in self._mask_layers:
            if layer.mask is None:
                stored_layers.append((layer.name, None, tuple(layer.local), bool(layer.visible)))
                continue
            full_layer = self._resize_mask(layer.mask, self._original_full.size)
            padded = mod.pad_mask(full_layer, pad_x, pad_y)
            stored_layers.append((layer.name, padded, tuple(layer.local), bool(layer.visible)))
        self._outpaint_layers = stored_layers or None

        self._ai_notice = ""
        worker = OutpaintWorker(self._original_full.copy(), ratio, self)
        worker.finishedWithImage.connect(self._on_ai_outpaint_finished)
        worker.failed.connect(self._on_ai_outpaint_failed)
        worker.notice.connect(self._on_ai_notice)
        self._outpaint_worker = worker
        self._refresh_ai_controls()
        self.statusBar().showMessage("AI 扩图中（首次加载模型会慢一些）...")
        worker.start()

    def _on_ai_outpaint_finished(self, image, elapsed):
        worker = self._outpaint_worker
        self._outpaint_worker = None
        if worker is not None:
            worker.deleteLater()

        stored_mask = self._outpaint_mask_full
        stored_layers = self._outpaint_layers
        self._outpaint_mask_full = None
        self._outpaint_layers = None
        if id(self._original_full) != self._outpaint_source_id:
            self._update_outpaint_controls()
            self._update_upscale_controls()
            self.statusBar().showMessage("图片已变化，本次 AI 扩图结果已丢弃。")
            return

        self._original_full = image
        self._original = make_preview(image)
        self._original_fast = make_preview(image, max_edge=700)
        # 最原始图像同步扩到同样大小的画布（原图居中、新增区域补黑），尺寸保持对齐
        pad_x, pad_y = getattr(self, "_outpaint_pad", (0, 0))
        self._pad_pristine_for_outpaint(pad_x, pad_y)
        self._invalidate_depth_state()  # 扩图改变了画面范围，景深与焦点标记重置
        self._reset_clone_state()  # 扩图画布尺寸变化，仿制取样点坐标失效
        self._ai_points = []
        self._ai_image_id = None
        if stored_layers is not None:
            new_layers = []
            for name, padded, local, visible in stored_layers:
                mask_preview = (
                    None if padded is None
                    else self._resize_mask(padded, self._original.size)
                )
                new_layers.append(MaskLayer(name, mask_preview, local, visible))
            self._mask_layers = new_layers
            if new_layers:
                self._active_mask_index = max(
                    0, min(len(new_layers) - 1, self._active_mask_index)
                )
            else:
                self._active_mask_index = -1
            active = self._active_mask_layer()
            self._canvas.set_mask(active.mask if active is not None else None)
            self._refresh_mask_list()
        elif stored_mask is not None:
            mask_preview = self._resize_mask(stored_mask, self._original.size)
            if self._mask_layers:
                active = self._active_mask_layer()
                if active is not None:
                    active.mask = mask_preview
                else:
                    self._mask_layers.append(MaskLayer("蒙版 1", mask_preview))
                    self._active_mask_index = 0
                self._refresh_mask_list()
            self._canvas.set_mask(mask_preview)
        else:
            self._clear_all_masks()

        self._view_reset_pending = True  # 扩图改变画布尺寸，回到适应窗口
        self._render()
        percent = int(round(self._outpaint_ratio * 100))
        self._snapshot(f"AI 扩图 +{percent}% · {elapsed:.1f} 秒", force=True)
        self._refresh_ai_controls()
        self._ai_status(
            f"AI 扩图完成：{image.width} × {image.height}，耗时 {elapsed:.1f} 秒"
            "（可 Ctrl+Z 撤销）"
        )

    def _on_ai_outpaint_failed(self, message):
        worker = self._outpaint_worker
        self._outpaint_worker = None
        self._outpaint_mask_full = None
        self._outpaint_layers = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_ai_controls()
        QMessageBox.warning(self, "AI 扩图失败", message)
        self.statusBar().showMessage(f"AI 扩图失败：{message}")

    # ---------- AI 降噪 ----------

    def _refresh_ai_controls(self):
        self._update_upscale_controls()
        self._update_outpaint_controls()
        self._update_denoise_controls()

    def _update_denoise_controls(self):
        button = getattr(self, "_denoise_button", None)
        if button is not None:
            button.setEnabled(
                self._denoise_available
                and self._original_full is not None
                and self._denoise_worker is None
                and self._outpaint_worker is None
                and self._upscale_worker is None
            )
        status = getattr(self, "_denoise_status", None)
        if status is None:
            return
        if self._denoise_available:
            status.setText("模型已就绪：SCUNet（本机推理，不联网）。")
        else:
            status.setText(
                "尚未启用：点击上方「一键安装 AI 功能」自动配置，或手动安装 onnxruntime"
                "并把 scunet_color_real_psnr.onnx（约 70MB）放到 ai/models/ 目录。"
            )

    def _on_denoise_progress(self, done, total):
        self.statusBar().showMessage(f"AI 降噪中：{done}/{total} 块...")

    def _on_ai_denoise(self):
        if (not self._denoise_available or self._original_full is None
                or self._denoise_worker is not None
                or self._outpaint_worker is not None
                or self._upscale_worker is not None):
            return
        try:
            ensure_ai_path()
            mod = importlib.import_module("ai.denoise_engine")
            if not mod.Denoiser().available():
                self._update_denoise_controls()
                QMessageBox.information(
                    self, "AI 降噪",
                    "缺少模型或推理依赖。请点击右侧「AI 功能」页顶部的「一键安装 AI 功能」；\n"
                    "或手动安装 onnxruntime 并把 scunet_color_real_psnr.onnx（约 70MB）"
                    "放到 ai/models/ 目录。",
                )
                return
        except Exception as e:
            QMessageBox.warning(self, "AI 降噪不可用", str(e))
            return

        strength = int(self._denoise_strength.value())
        if strength == 0:
            # 默认不启用降噪；点「AI 降噪」时自动切到 50% 推荐强度
            self._denoise_strength.setValue(50)
            strength = 50
        self._denoise_source_id = id(self._original_full)
        self._ai_notice = ""
        worker = DenoiseWorker(self._original_full.copy(), strength, self)
        worker.progressChanged.connect(self._on_denoise_progress)
        worker.finishedWithImage.connect(self._on_ai_denoise_finished)
        worker.failed.connect(self._on_ai_denoise_failed)
        worker.notice.connect(self._on_ai_notice)
        self._denoise_worker = worker
        self._refresh_ai_controls()
        self.statusBar().showMessage(
            f"AI 降噪中（强度 {strength}%，首次加载模型会慢一些）..."
        )
        worker.start()

    def _on_ai_denoise_finished(self, image, elapsed):
        worker = self._denoise_worker
        self._denoise_worker = None
        if worker is not None:
            worker.deleteLater()

        if id(self._original_full) != self._denoise_source_id:
            self._refresh_ai_controls()
            self.statusBar().showMessage("图片已变化，本次 AI 降噪结果已丢弃。")
            return

        self._original_full = image
        self._original = make_preview(image)
        self._original_fast = make_preview(image, max_edge=700)
        self._invalidate_depth_state(clear_focus=False)  # 画面内容变了，景深需重算
        self._reset_clone_state(clear_source=False)
        self._ai_points = []
        self._ai_image_id = None
        if self._split_compare_ref is not None:
            self._split_compare_ref = None
        self._render()
        self._snapshot(f"AI 降噪 · {elapsed:.1f} 秒", force=True)
        self._refresh_ai_controls()
        self._ai_status(
            f"AI 降噪完成，耗时 {elapsed:.1f} 秒（可 Ctrl+Z 撤销）"
        )

    def _on_ai_denoise_failed(self, message):
        worker = self._denoise_worker
        self._denoise_worker = None
        if worker is not None:
            worker.deleteLater()
        self._refresh_ai_controls()
        QMessageBox.warning(self, "AI 降噪失败", message)
        self.statusBar().showMessage(f"AI 降噪失败：{message}")
