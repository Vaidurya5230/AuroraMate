"""AuroraMate AI 模型下载器（独立绿色程序，无需用户安装 Python）。

双击运行即可选择目标文件夹，下载 AI 消除/扩图（LaMa）、AI 超分（Real-ESRGAN）
AI 降噪（SCUNet）与镜头模糊的景深模型（Depth Anything V2 Small）四个 ONNX 模型，逐个校验 SHA-256；已存在且校验通过则跳过。

命令行模式（供测试/自动化使用）：
    python tools/model_downloader.py --cli --dir "D:/Programs/AuroraMate/ai/models"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from setup_ai import MODELS, sha256_file  # noqa: E402

MODEL_USES = {
    "lama_fp32.onnx": "AI 消除 / AI 扩图",
    "realesrgan_x4plus.onnx": "AI 超分辨率",
    "scunet_color_real_psnr.onnx": "AI 降噪",
}


def default_models_dir(base: str | None = None) -> str:
    """推断模型应该放到的文件夹。

    绿色 exe 通常放在项目根目录、tools/ 目录或便携包中，按相邻 ai/ 目录推断；
    找不到时退回到「当前位置/ai/models」。
    """
    if getattr(sys, "frozen", False):
        base = base or os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = base or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base, "ai", "models"),
        os.path.join(base, "..", "ai", "models"),
    ]
    if os.path.basename(base).lower() == "tools":
        candidates.insert(0, os.path.join(os.path.dirname(base), "ai", "models"))
    for path in candidates:
        parent = os.path.dirname(os.path.abspath(path))
        if os.path.isdir(parent):
            return os.path.abspath(path)
    return os.path.abspath(candidates[0])


def download_model(name: str, spec: dict, models_dir: str,
                   log=None, tick=None, timeout: int = 90) -> tuple[bool, str]:
    """下载并校验单个模型；已存在且校验通过则跳过。返回 (成功, 说明)。"""
    def emit(msg: str):
        if log:
            log(msg)

    os.makedirs(models_dir, exist_ok=True)
    dest = os.path.join(models_dir, name)
    expected = spec["sha256"]

    if os.path.isfile(dest):
        got = sha256_file(dest)
        if got == expected:
            emit(f"[已就绪] {name}（SHA-256 校验通过，跳过下载）")
            return True, "已就绪"
        emit(f"[校验不符] {name}，将重新下载")

    tmp = dest + ".part"
    last_error = "未知错误"
    for url in spec["urls"]:
        emit(f"下载 {name}（约 {spec['size_mb']} MB）：{url.split('/')[2]}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AuroraMate-model-setup"})
            t0 = time.time()
            total = 0
            done = 0
            last_tick = -1
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                if tick:
                    tick(0, total)
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    done += len(block)
                    if tick and (done - last_tick >= (4 << 20) or done == total):
                        last_tick = done
                        tick(done, total)
            if total and done != total:
                last_error = f"下载不完整（{done}/{total} 字节）"
                emit(f"  {last_error}，换下一个源")
                continue
            got = sha256_file(tmp)
            if got != expected:
                last_error = f"SHA-256 不匹配（{got[:12]}...）"
                emit(f"  {last_error}，换下一个源")
                continue
            os.replace(tmp, dest)
            emit(f"[完成] {name}，耗时 {time.time() - t0:.1f} 秒，校验通过")
            return True, "下载完成"
        except Exception as e:
            last_error = str(e)
            emit(f"  下载失败：{last_error}")
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    emit(f"[失败] {name}：{last_error}")
    return False, last_error


def download_all(models_dir: str, log=None, tick=None) -> bool:
    ok = True
    for name, spec in MODELS.items():
        success, _ = download_model(name, spec, models_dir, log=log, tick=tick)
        ok = success and ok
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AuroraMate AI 模型下载器")
    parser.add_argument("--cli", action="store_true", help="无界面运行，输出到控制台")
    parser.add_argument("--dir", default=None, help="模型保存目录，默认自动推断")
    args = parser.parse_args(argv)
    target = os.path.abspath(args.dir) if args.dir else default_models_dir()

    if args.cli:
        print("AuroraMate AI 模型下载器，目标目录：" + target, flush=True)
        ok = download_all(target, log=print)
        print("全部就绪" if ok else "部分模型下载失败", flush=True)
        return 0 if ok else 1

    from PySide6.QtCore import Qt, QThread, QUrl, Signal
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import (
        QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
        QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
        QVBoxLayout, QWidget,
    )

    class Worker(QThread):
        logMessage = Signal(str)
        progressChanged = Signal(int, int)
        finishedAll = Signal(bool)
        failed = Signal(str)

        def __init__(self, models_dir: str, parent=None):
            super().__init__(parent)
            self._dir = models_dir

        def run(self):
            try:
                ok = download_all(
                    self._dir,
                    log=self.logMessage.emit,
                    tick=self.progressChanged.emit,
                )
                self.finishedAll.emit(ok)
            except Exception as e:
                self.failed.emit(str(e))

    class Window(QWidget):
        def __init__(self, initial_dir: str):
            super().__init__()
            self.setWindowTitle("AuroraMate AI 模型下载器")
            self.resize(640, 500)
            self._worker = None

            root = QVBoxLayout(self)
            root.addWidget(QLabel("下载 AI 功能所需的模型（约 430 MB，自动校验 SHA-256）"))
            root.addWidget(QLabel(
                "包含：LaMa（AI 消除 / 扩图 199MB）、Real-ESRGAN（超分 64MB）、"
                "SCUNet（降噪 70MB）"
            ))
            dir_row = QHBoxLayout()
            dir_row.addWidget(QLabel("保存位置："))
            self.dir_edit = QLineEdit(initial_dir)
            dir_row.addWidget(self.dir_edit, stretch=1)
            browse = QPushButton("浏览...")
            browse.clicked.connect(self._choose_dir)
            dir_row.addWidget(browse)
            root.addLayout(dir_row)

            tip = QLabel(
                "默认自动定位到 AuroraMate 源码目录的 ai/models，也可点「浏览...」指定文件夹；"
                "已校验通过的文件会自动跳过，可重复运行补下缺失模型。"
                "下载完成后打开源码版 AuroraMate 即可使用 AI 功能。"
            )
            tip.setWordWrap(True)
            tip.setStyleSheet("color: #777;")
            root.addWidget(tip)

            self.progress = QProgressBar()
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            root.addWidget(self.progress)
            self.status = QLabel("准备就绪，点击「开始下载」")
            root.addWidget(self.status)

            self.log = QPlainTextEdit()
            self.log.setReadOnly(True)
            root.addWidget(self.log, stretch=1)
            self._append("目标文件夹：" + initial_dir)
            for name, spec in MODELS.items():
                self._append(f"  · {name}（约 {spec['size_mb']} MB）— {MODEL_USES.get(name, '')}")

            btn_row = QHBoxLayout()
            self.start_btn = QPushButton("开始下载")
            self.start_btn.clicked.connect(self._start)
            open_btn = QPushButton("打开模型文件夹")
            open_btn.clicked.connect(self._open_folder)
            close_btn = QPushButton("关闭")
            close_btn.clicked.connect(self.close)
            btn_row.addWidget(self.start_btn)
            btn_row.addWidget(open_btn)
            btn_row.addStretch()
            btn_row.addWidget(close_btn)
            root.addLayout(btn_row)

        def _append(self, text: str):
            self.log.appendPlainText(text)

        def _choose_dir(self):
            picked = QFileDialog.getExistingDirectory(
                self, "选择模型保存文件夹", self.dir_edit.text().strip() or os.getcwd()
            )
            if picked:
                self.dir_edit.setText(picked)

        def _open_folder(self):
            target = self.dir_edit.text().strip()
            if os.path.isdir(target):
                QDesktopServices.openUrl(QUrl.fromLocalFile(target))
            else:
                QMessageBox.information(self, "提示", "目标文件夹还不存在，先点「开始下载」创建它。")

        def _on_tick(self, done: int, total: int):
            if total:
                self.progress.setValue(min(100, int(done / total * 100)))

        def _start(self):
            if self._worker is not None:
                return
            target = self.dir_edit.text().strip()
            if not target:
                QMessageBox.warning(self, "提示", "请先选择保存位置。")
                return
            self.start_btn.setEnabled(False)
            self.progress.setValue(0)
            self.status.setText("正在下载并校验模型，请耐心等待...")
            self._append("=== 开始下载 ===")
            worker = Worker(target, self)
            worker.logMessage.connect(self._append)
            worker.progressChanged.connect(self._on_tick)
            worker.finishedAll.connect(self._done)
            worker.failed.connect(self._failed)
            self._worker = worker
            worker.start()

        def _release(self):
            if self._worker is not None:
                self._worker.deleteLater()
                self._worker = None
            self.start_btn.setEnabled(True)

        def _done(self, ok: bool):
            self._release()
            if ok:
                self.progress.setValue(100)
                self.status.setText("全部就绪！打开源码版 AuroraMate 即可使用 AI 功能。")
                self._append("=== 全部模型已就绪 ===")
                QMessageBox.information(
                    self, "下载完成",
                    "四个 AI 模型已下载并校验通过，\n"
                    "现在打开 AuroraMate（源码版）即可使用 AI 功能。"
                )
            else:
                self.status.setText("部分模型下载失败，可检查网络后重试。")
                self._append("=== 部分模型未完成 ===")
                QMessageBox.warning(
                    self, "下载未完成",
                    "部分模型下载失败，请检查网络后再次点击「开始下载」；\n"
                    "已下载好的会自动跳过。"
                )

        def _failed(self, message: str):
            self._release()
            self.status.setText("发生错误：" + message)
            self._append("发生错误：" + message)
            QMessageBox.critical(self, "错误", message)

    app = QApplication.instance() or QApplication([])
    window = Window(target)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
