"""AuroraMate Windows 安装器（单文件 exe，PySide6 GUI）。

把应用压缩包附加在本 exe 末尾，运行时读出并解压到安装目录，
创建开始菜单/桌面快捷方式，并生成一个卸载脚本。
不依赖 Inno Setup / NSIS / 7-Zip / tkinter。

附加格式：exe 文件尾部 = payload.zip 字节 + b"AMST" + 4 字节 zip 长度(小端)。
"""

import io
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

def _read_app_version():
    """从仓库根目录 VERSION 读取版本号（打包后在 exe 同目录/上级找）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "VERSION"),
        os.path.join(getattr(sys, "_MEIPASS", here), "VERSION"),
        os.path.join(here, "VERSION"),
    ]
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                value = f.read().strip().splitlines()[0].strip()
            if value:
                return value
        except (OSError, IndexError):
            continue
    return "0.0"


APP_NAME = "AuroraMate"
APP_VERSION = _read_app_version()
EXE_NAME = "AuroraMate.exe"
MAGIC = b"AMST"


def read_payload():
    """从自身末尾读出附加的 zip 数据，返回字节串。"""
    here = os.path.abspath(sys.executable)
    with open(here, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(size - 8)
        tail = fh.read(8)
        if len(tail) != 8 or tail[:4] != MAGIC:
            raise RuntimeError("安装包损坏：找不到末尾的数据标记。")
        payload_len = struct.unpack("<I", tail[4:])[0]
        fh.seek(size - 8 - payload_len)
        data = fh.read(payload_len)
    if len(data) != payload_len:
        raise RuntimeError("安装包损坏：数据长度不符。")
    return data


def default_install_dir():
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(local, APP_NAME)


def create_shortcut(lnk_path, target, workdir, description, icon=None):
    """用 PowerShell 的 WScript.Shell 创建 .lnk 快捷方式。"""
    def q(s):
        return s.replace("'", "''")

    icon_line = f'$s.IconLocation = "{q(icon)},0"' if icon else ""
    ps = f"""
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut("{q(lnk_path)}")
$s.TargetPath = "{q(target)}"
$s.WorkingDirectory = "{q(workdir)}"
$s.Description = "{q(description)}"
{icon_line}
$s.Save()
"""
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        check=True, capture_output=True, text=True,
    )


def install(dest, progress, desktop_shortcut=False):
    payload = read_payload()
    os.makedirs(dest, exist_ok=True)
    # 先解压到临时目录，成功后再搬过去，避免中途失败留下半套文件
    staging = tempfile.mkdtemp(prefix="auroramate_install_", dir=os.path.dirname(dest))
    try:
        with ZipFile(io.BytesIO(payload)) as zf:
            names = zf.namelist()
            for i, name in enumerate(names):
                zf.extract(name, staging)
                if i % 20 == 0:
                    progress(i / max(1, len(names)))
        for item in os.listdir(staging):
            src = os.path.join(staging, item)
            dst = os.path.join(dest, item)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            elif os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)
        progress(1.0)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    exe_path = os.path.join(dest, EXE_NAME)
    icon = os.path.join(dest, "_internal", "resources", "app_icon.ico")
    if not os.path.exists(icon):
        icon = None

    # 卸载脚本写到安装目录
    uninstall_bat = os.path.join(dest, "uninstall.bat")
    with open(uninstall_bat, "w", encoding="gbk") as f:
        f.write("@echo off\n")
        f.write(f"echo 正在卸载 {APP_NAME}...\n")
        f.write(f"taskkill /IM {EXE_NAME} /F >nul 2>&1\n")
        f.write("timeout /t 1 /nobreak >nul\n")
        f.write('rd /s /q "%~dp0"\n')
        f.write(f"echo 卸载完成。自定义滤镜保存在 文档\\{APP_NAME}\\LUTs，未删除。\n")
        f.write("pause\n")

    # 开始菜单快捷方式（启动 + 卸载）
    programs = os.environ.get("APPDATA")
    start_menu = os.path.join(programs, "Microsoft", "Windows", "Start Menu", "Programs") if programs else None
    if start_menu and os.path.isdir(start_menu):
        group = os.path.join(start_menu, APP_NAME)
        os.makedirs(group, exist_ok=True)
        create_shortcut(os.path.join(group, f"{APP_NAME}.lnk"), exe_path, dest,
                        f"{APP_NAME} {APP_VERSION}", icon)
        create_shortcut(os.path.join(group, "卸载 AuroraMate.lnk"),
                        uninstall_bat, dest, "卸载 AuroraMate")

    if desktop_shortcut:
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        if os.path.isdir(desktop):
            create_shortcut(os.path.join(desktop, f"{APP_NAME}.lnk"), exe_path, dest,
                            f"{APP_NAME} {APP_VERSION}", icon)

    return exe_path


class Installer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION} 安装")
        self.setFixedSize(520, 300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)

        title = QLabel(f"{APP_NAME} {APP_VERSION}")
        title.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        layout.addWidget(title)
        layout.addWidget(QLabel("让每一道光，都恰到好处"))

        layout.addSpacing(16)
        layout.addWidget(QLabel("安装位置："))
        row = QHBoxLayout()
        self.dest_edit = QLabel(default_install_dir())
        self.dest_edit.setStyleSheet("border:1px solid #ccc; padding:4px;")
        row.addWidget(self.dest_edit, 1)
        browse = QPushButton("浏览...")
        browse.clicked.connect(self._browse)
        row.addWidget(browse)
        layout.addLayout(row)

        self.desktop_check = QCheckBox("创建桌面快捷方式")
        self.desktop_check.setChecked(True)
        layout.addWidget(self.desktop_check)

        layout.addSpacing(16)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.status = QLabel("准备就绪，点击「安装」开始")
        layout.addWidget(self.status)
        layout.addStretch(1)

        btnrow = QHBoxLayout()
        btnrow.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setFixedWidth(90)
        cancel.clicked.connect(self.close)
        btnrow.addWidget(cancel)
        self.install_btn = QPushButton("安装")
        self.install_btn.setFixedWidth(90)
        self.install_btn.clicked.connect(self._do_install)
        btnrow.addWidget(self.install_btn)
        layout.addLayout(btnrow)

        self.dest = default_install_dir()

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "选择安装目录", self.dest)
        if d:
            self.dest = d
            self.dest_edit.setText(d)

    def _do_install(self):
        self.install_btn.setEnabled(False)
        try:
            exe_path = install(self.dest, self._set_progress,
                               desktop_shortcut=self.desktop_check.isChecked())
            self._set_progress(1.0)
            reply = QMessageBox.question(
                self, "安装完成",
                f"{APP_NAME} 已安装到：\n{self.dest}\n\n现在启动吗？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                subprocess.Popen([exe_path], cwd=self.dest)
            self.close()
        except Exception as e:
            QMessageBox.critical(self, "安装失败", str(e))
            self.install_btn.setEnabled(True)

    def _set_progress(self, p):
        self.progress.setValue(int(p * 100))
        self.status.setText(f"正在安装... {int(p * 100)}%")
        QApplication.processEvents()


if __name__ == "__main__":
    app = QApplication([])
    window = Installer()
    window.show()
    app.exec()
