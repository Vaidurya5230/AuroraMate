"""检查 GitHub Releases 是否有新版本（只提示，不自动下载/安装）。"""

from __future__ import annotations

import json
import re
import urllib.request

from PySide6.QtCore import QThread, Signal

RELEASES_API = "https://api.github.com/repos/Vaidurya5230/AuroraMate/releases/latest"
RELEASES_PAGE = "https://github.com/Vaidurya5230/AuroraMate/releases"


def parse_version(text) -> tuple:
    """把 'v0.6' / 'AuroraMate v0.10.2' 之类转成可比较的数字元组。"""
    numbers = re.findall(r"\d+", str(text or ""))
    return tuple(int(n) for n in numbers[:4])


def is_newer(latest, current) -> bool:
    """latest 是否比 current 新；解析不到 latest 时返回 False。"""
    a = parse_version(latest)
    b = parse_version(current)
    if not a:
        return False
    length = max(len(a), len(b))
    a = a + (0,) * (length - len(a))
    b = b + (0,) * (length - len(b))
    return a > b


def fetch_latest_release(timeout: int = 8):
    """查询最新 Release，返回 (tag_name, html_url)。"""
    req = urllib.request.Request(
        RELEASES_API,
        headers={
            "User-Agent": "AuroraMate-update-check",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    tag = str(data.get("tag_name") or "").strip()
    url = str(data.get("html_url") or RELEASES_PAGE).strip() or RELEASES_PAGE
    return tag, url


class UpdateCheckWorker(QThread):
    checked = Signal(str, str, str)  # (最新版本号, 页面地址, 错误信息)

    def run(self):
        try:
            tag, url = fetch_latest_release()
            self.checked.emit(tag, url, "")
        except Exception as e:
            self.checked.emit("", "", str(e))
