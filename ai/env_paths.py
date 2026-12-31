"""AI 数据目录与运行时路径解析（源码版与打包版共用）。

源码版：
    模型在仓库 `ai/models/`，onnxruntime 由 `.venv` 提供。
打包版（PyInstaller 冻结后）：
    Python 依赖与模型不能写进安装目录（Program Files 无写权限），
    统一放到 `%LOCALAPPDATA%\\AuroraMate\\ai\\`：
        models/    三个 .onnx 模型
        runtime/   运行时解压的 onnxruntime wheel（site-packages 结构）
    启动时把 runtime/ 加入 sys.path 即可 `import onnxruntime`。

环境变量 `AURORAMATE_AI_DIR` 可覆盖数据根目录（测试与便携调试用）。
"""

from __future__ import annotations

import os
import sys

APP_NAME = "AuroraMate"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def ai_data_dir() -> str:
    override = os.environ.get("AURORAMATE_AI_DIR")
    if override:
        return override
    if is_frozen():
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, APP_NAME, "ai")
    return os.path.dirname(os.path.abspath(__file__))


def models_dir() -> str:
    return os.path.join(ai_data_dir(), "models")


def runtime_dir() -> str:
    """打包版运行时依赖（onnxruntime）解压目录，也是 sys.path 的一项。"""
    return os.path.join(ai_data_dir(), "runtime")


def activate_runtime() -> str:
    """把运行时目录加入 sys.path（若存在），返回该目录。

    重复调用无副作用；同时为 onnxruntime 的 DLL 注册搜索目录。
    """
    rt = runtime_dir()
    if not os.path.isdir(rt):
        return rt
    if rt not in sys.path:
        sys.path.insert(0, rt)
    capi = os.path.join(rt, "onnxruntime", "capi")
    if os.path.isdir(capi) and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(capi)
        except OSError:
            pass
    return rt


def onnxruntime_ready() -> bool:
    """当前环境能否真正导入 onnxruntime（打包版安装后用于验收）。"""
    activate_runtime()
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False
