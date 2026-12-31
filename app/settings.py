"""界面偏好与最近文件持久化（QSettings 封装）。

环境变量 `AURORAMATE_SETTINGS_FILE` 可指向一个 ini 文件（测试用）；
单元测试运行时默认落到临时 ini，避免污染用户真实设置。
"""

from __future__ import annotations

import os
import sys
import tempfile

from PySide6.QtCore import QSettings

MAX_RECENT_FILES = 8


def _settings_path() -> str:
    override = os.environ.get("AURORAMATE_SETTINGS_FILE")
    if override:
        return override
    if "unittest" in sys.modules:
        return os.path.join(
            tempfile.gettempdir(), f"auroramate_test_settings_{os.getpid()}.ini"
        )
    return ""


def get_settings() -> QSettings:
    """返回应用 QSettings；每次新建实例，方便测试切换环境变量。"""
    path = _settings_path()
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings("AuroraMate", "AuroraMate")


def _as_str_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    try:
        return [str(v) for v in value if str(v).strip()]
    except TypeError:
        return []


def load_recent_files() -> list:
    settings = get_settings()
    files = _as_str_list(settings.value("recent/files", []))
    return [os.path.normpath(p) for p in files][:MAX_RECENT_FILES]


def save_recent_files(paths) -> None:
    settings = get_settings()
    settings.setValue("recent/files", list(paths)[:MAX_RECENT_FILES])
    settings.sync()


def add_recent_file(path: str) -> list:
    """把刚打开的路径放到最近列表最前（去重，最多 MAX_RECENT_FILES 条）。"""
    path = os.path.abspath(path)
    paths = [p for p in load_recent_files()
             if os.path.normcase(p) != os.path.normcase(path)]
    paths.insert(0, path)
    paths = paths[:MAX_RECENT_FILES]
    save_recent_files(paths)
    return paths


def remove_recent_file(path: str) -> list:
    paths = [p for p in load_recent_files()
             if os.path.normcase(p) != os.path.normcase(os.path.abspath(path))]
    save_recent_files(paths)
    return paths


def clear_recent_files() -> None:
    save_recent_files([])


def get_last_dir() -> str:
    directory = get_settings().value("paths/last_dir", "", type=str)
    return directory if directory and os.path.isdir(directory) else ""


def set_last_dir(path: str) -> None:
    """记录上次打开/导出所在目录（传文件则取所在目录）。"""
    if not path:
        return
    directory = path if os.path.isdir(path) else os.path.dirname(path)
    if directory and os.path.isdir(directory):
        settings = get_settings()
        settings.setValue("paths/last_dir", directory)
        settings.sync()
