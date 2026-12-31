"""应用日志与未捕获异常记录。

打包版没有控制台，闪退时用户只看到窗口消失。这里把日志写到
`%LOCALAPPDATA%\\AuroraMate\\logs\\auroramate.log`，并用 sys.excepthook /
threading.excepthook 记下所有未捕获异常，方便排查。
环境变量 `AURORAMATE_LOG_DIR` 可覆盖目录（测试用）。
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import traceback


def log_dir() -> str:
    override = os.environ.get("AURORAMATE_LOG_DIR")
    if override:
        return override
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "AuroraMate", "logs")


def log_file() -> str:
    return os.path.join(log_dir(), "auroramate.log")


def setup_logging(level: int = logging.INFO) -> str:
    """初始化日志文件与全局异常钩子，返回日志文件路径。"""
    directory = log_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        directory = tempfile.gettempdir()
    path = os.path.abspath(os.path.join(directory, "auroramate.log"))

    root = logging.getLogger()
    root.setLevel(level)
    already = any(
        isinstance(h, logging.FileHandler)
        and os.path.abspath(getattr(h, "baseFilename", "")) == path
        for h in root.handlers
    )
    if not already:
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        ))
        root.addHandler(handler)

    crash_log = logging.getLogger("auroramate.crash")
    previous = sys.excepthook

    def _excepthook(exc_type, exc_value, exc_tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            crash_log.critical(
                "未捕获异常：\n%s",
                "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
            )
        try:
            previous(exc_type, exc_value, exc_tb)
        except Exception:
            pass

    sys.excepthook = _excepthook

    if hasattr(threading, "excepthook"):
        previous_thread = threading.excepthook

        def _thread_excepthook(args):
            crash_log.critical(
                "后台线程未捕获异常（%s）：\n%s",
                getattr(args.thread, "name", "thread"),
                "".join(traceback.format_exception(
                    args.exc_type, args.exc_value, args.exc_traceback
                )),
            )
            try:
                previous_thread(args)
            except Exception:
                pass

        threading.excepthook = _thread_excepthook

    logging.getLogger(__name__).info("日志已初始化：%s", path)
    return path
