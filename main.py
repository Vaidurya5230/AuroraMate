"""AuroraMate 程序入口。

所有界面代码在 app/ 目录，所有图像处理代码在 engine/ 目录。
运行方式：双击 run.bat，或终端执行 .venv/Scripts/python.exe main.py
"""

import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

from app.main_window import MainWindow


def resource_path(relative):
    """定位资源文件，兼容开发模式和 PyInstaller 打包模式。

    开发模式：资源在项目根目录的 resources/ 下。
    打包模式：PyInstaller 把资源解压到 sys._MEIPASS 临时目录。
    """
    if hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "resources", relative)


ICON_PATH = resource_path("app_icon.png")
SPLASH_PATH = resource_path("splash.png")


def load_splash_duration():
    """从 resources/brand.json 读取启动画面停留毫秒数，失败用默认 1200。"""
    try:
        import json
        cfg_path = os.path.join(os.path.dirname(SPLASH_PATH), "brand.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            value = int(json.load(f).get("splash_duration_ms", 1200))
        return max(0, value)
    except Exception:
        return 1200


def main():
    app = QApplication(sys.argv)

    # 启动画面
    splash = None
    if os.path.exists(SPLASH_PATH):
        splash = QSplashScreen(QPixmap(SPLASH_PATH))
        splash.setWindowFlag(Qt.FramelessWindowHint)
        splash.show()
        app.processEvents()

    # 应用图标
    if os.path.exists(ICON_PATH):
        app.setWindowIcon(QIcon(ICON_PATH))

    window = MainWindow()
    if os.path.exists(ICON_PATH):
        window.setWindowIcon(QIcon(ICON_PATH))

    def finish_startup():
        window.show()
        if splash is not None:
            splash.finish(window)

    # 让启动画面停留片刻，再显示主窗口（时长可在 brand.json 里改）
    QTimer.singleShot(load_splash_duration(), finish_startup)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
