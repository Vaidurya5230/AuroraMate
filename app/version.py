"""应用版本号：统一从仓库根目录的 VERSION 文件读取。

打包后 VERSION 会被打进 _MEIPASS 根目录（见 AuroraMate.spec 的 datas）。
读不到 VERSION 时退回 resources/brand.json 的 version 字段，
再不行用 FALLBACK_VERSION，保证任何情况下都能启动。
"""

from __future__ import annotations

import json
import os
import sys

FALLBACK_VERSION = "0.0"

# 兼容旧测试/调用：a version module may expose this alias
VERSION_FILE = "VERSION"


def _base_dir() -> str:
    return getattr(sys, "_MEIPASS", None) or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )


def _read_version_file(base: str) -> str:
    path = os.path.join(base, VERSION_FILE)
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = f.read().strip()
        if value:
            return value.splitlines()[0].strip()
    except OSError:
        pass
    return ""


def app_version() -> str:
    base = _base_dir()
    value = _read_version_file(base)
    if value:
        return value
    # 兜底：旧版 brand.json 里仍保留 version，双保险
    try:
        brand = os.path.join(base, "resources", "brand.json")
        with open(brand, "r", encoding="utf-8") as f:
            value = str(json.load(f).get("version") or "").strip()
        if value:
            return value
    except Exception:
        pass
    return FALLBACK_VERSION
