"""内置镜头库（engine 层）：随程序打包的 lensfun 开源镜头数据库。

数据来自 https://github.com/lensfun/lensfun 的 data/db/*.xml（CC BY-SA 3.0），
打包在 resources/lensfun/ 下。打开照片时按 EXIF 的镜头型号与焦距自动匹配，
让没有 .lcp 文件的用户也能直接用畸变/暗角校正；也可以在界面里手动选镜头。

数据库体积约 5 MB，首次使用时才解析（带缓存），不影响启动速度。
"""

from __future__ import annotations

import glob
import logging
import os
import re
import sys
from functools import lru_cache

from .lens import load_lensfun_entries, profile_from_entry

log = logging.getLogger(__name__)


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(text or "").lower())


def bundled_dir() -> str:
    """内置镜头库所在目录：打包后取 _internal/resources/lensfun，源码运行取仓库 resources/lensfun。"""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        packed = os.path.join(base, "resources", "lensfun")
        if os.path.isdir(packed):
            return packed
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "resources", "lensfun")


@lru_cache(maxsize=1)
def _index() -> dict:
    """解析内置镜头库，返回 {"by_name": {规范名: 条目}, "names": [显示名...]}。"""
    by_name: dict[str, dict] = {}
    folder = bundled_dir()
    for path in sorted(glob.glob(os.path.join(folder, "*.xml"))):
        try:
            entries = load_lensfun_entries(path)
        except Exception:
            log.exception("解析内置镜头库失败：%s", path)
            continue
        for entry in entries:
            model = (entry.get("model") or "").strip()
            key = _norm(model)
            if not key or key in by_name:
                continue
            by_name[key] = entry
    names = sorted((e.get("model") or "").strip() for e in by_name.values())
    return {"by_name": by_name, "names": names}


def available() -> bool:
    """内置镜头库是否存在可用数据。"""
    return bool(_index()["by_name"])


def all_lens_names() -> list:
    """内置镜头库里所有镜头的显示名（排序后）。"""
    return list(_index()["names"])


def is_builtin_name(name: str) -> bool:
    return _norm(name) in _index()["by_name"]


def find_entry(lens_model: str):
    """按镜头型号在库里找条目：先精确（去符号、小写）比较，再做包含匹配。

    包含匹配命中多个时取名字最短的那个（标准镜头名优先于 "+1.4x" 等增广变体）。
    """
    key = _norm(lens_model)
    if not key:
        return None
    index = _index()["by_name"]
    if key in index:
        return index[key]
    hits = [entry for k, entry in index.items() if key in k]
    if not hits:
        hits = [entry for k, entry in index.items() if k in key]
    if not hits and "+" in str(lens_model):
        # 带增广镜/增倍镜的型号（"EF70-200mm f/4L IS USM +1.4x"）退回到基础镜头名再匹配
        base = _norm(str(lens_model).split("+", 1)[0])
        if base:
            hits = [entry for k, entry in index.items() if k.endswith(base)]
    if not hits:
        return None
    lengths = [len(_norm(e.get("model") or "")) for e in hits]
    best = [e for e, length in zip(hits, lengths) if length == min(lengths)]
    return best[0] if len(best) == 1 else None


def find_builtin_profile(lens_model: str, focal: float = 0.0,
                         aperture: float = 0.0) -> dict | None:
    """按镜头型号（可带拍摄焦距/光圈）生成镜头校正参数；找不到返回 None。"""
    if not lens_model:
        return None
    entry = find_entry(lens_model)
    if entry is None:
        return None
    try:
        return profile_from_entry(entry, focal, aperture)
    except Exception:
        log.exception("生成内置镜头配置失败：%s", lens_model)
        return None


def profile_for_name(name: str, focal: float = 0.0, aperture: float = 0.0) -> dict | None:
    """按内置库列表里的镜头名（显示名）生成镜头校正参数。"""
    entry = _index()["by_name"].get(_norm(name))
    if entry is None:
        return None
    try:
        return profile_from_entry(entry, focal, aperture)
    except Exception:
        log.exception("生成内置镜头配置失败：%s", name)
        return None
