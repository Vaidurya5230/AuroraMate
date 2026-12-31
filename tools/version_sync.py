"""版本号统一与同步工具。

唯一版本源是仓库根目录的 VERSION 文件（纯文本，例如 0.6）。
本工具负责：
- 读取/校验版本号格式
- 递增小版本号，并同步 resources/brand.json 里的 version 与 version_text
- 根据 installer/installer_template.iss 渲染当前版本对应的 Inno Setup 脚本
- 检查各处的版本号是否一致（VERSION / brand.json / setup_app.py / 最新 iss）

命令行用法：
    python tools/version_sync.py --check
    python tools/version_sync.py --sync           # 用 VERSION 覆盖 brand.json 等
    python tools/version_sync.py --bump           # 小版本 +1 并同步
    python tools/version_sync.py --render-iss --source-dir "..\\dist_v07\\AuroraMate"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT / "VERSION"
BRAND_FILE = ROOT / "resources" / "brand.json"
ISS_TEMPLATE = ROOT / "installer" / "installer_template.iss"
SETUP_APP = ROOT / "installer" / "setup_app.py"

VERSION_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")


def is_valid_version(value: str) -> bool:
    return bool(VERSION_RE.match(str(value or "").strip()))


def read_version(root: Path = ROOT) -> str:
    path = Path(root) / "VERSION"
    value = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not is_valid_version(value):
        raise ValueError(f"VERSION 文件内容不是合法版本号：{value!r}")
    return value


def version_text(version: str) -> str:
    """启动画面上的版本文字。"""
    return f"v {version}  ·  正在启动..."


def sync_readmes(version: str, root: Path = ROOT) -> list[str]:
    """把 README 里下载链接的版本号同步为当前版本，返回实际改动的文件名。"""
    pattern = re.compile(r"AuroraMate_v\d+(?:\.\d+)+_(Setup\.exe|Windows\.zip)")
    changed = []
    for name in ("README.md", "README_EN.md"):
        path = Path(root) / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        new_text = pattern.sub(lambda m: f"AuroraMate_v{version}_{m.group(1)}", text)
        if new_text != text:
            path.write_text(new_text, encoding="utf-8")
            changed.append(name)
    return changed


def write_version(version: str, root: Path = ROOT) -> None:
    version = str(version).strip()
    if not is_valid_version(version):
        raise ValueError(f"非法版本号：{version!r}")
    root = Path(root)
    (root / "VERSION").write_text(version + "\n", encoding="utf-8")
    brand_path = root / "resources" / "brand.json"
    try:
        brand = json.loads(brand_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        brand = {}
    brand["version"] = version
    brand["version_text"] = version_text(version)
    brand_path.parent.mkdir(parents=True, exist_ok=True)
    brand_path.write_text(
        json.dumps(brand, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sync_readmes(version, root)


def sync_version(root: Path = ROOT) -> str:
    """把 VERSION 同步到 brand.json（version / version_text）。"""
    version = read_version(root)
    write_version(version, root)
    return version


def bump_version(root: Path = ROOT, part: str = "minor") -> str:
    """递增版本号并同步：0.6 -> 0.7（minor，默认）或 0.6.0 -> 0.6.1（patch）。"""
    current = read_version(root)
    nums = [int(x) for x in current.split(".")]
    while len(nums) < 3:
        nums.append(0)
    if part == "patch":
        nums[2] += 1
    elif part == "major":
        nums[0] += 1
        nums[1] = 0
        nums[2] = 0 if len(current.split(".")) >= 3 else None
    else:
        nums[1] += 1
        nums[2] = 0 if len(current.split(".")) >= 3 else None
    pieces = [str(nums[0]), str(nums[1])]
    if nums[2] is not None:
        pieces.append(str(nums[2]))
    new_version = ".".join(pieces)
    write_version(new_version, root)
    return new_version


def render_iss(version: str, source_dir: str, root: Path = ROOT) -> str:
    """渲染 Inno Setup 脚本内容（模板里用 @VERSION@ / @SOURCE_DIR@ 占位）。"""
    template = (Path(root) / "installer" / "installer_template.iss").read_text(encoding="utf-8")
    return (
        template.replace("@VERSION@", version)
        .replace("@SOURCE_DIR@", source_dir)
    )


def write_iss(version: str, source_dir: str, root: Path = ROOT) -> Path:
    content = render_iss(version, source_dir, root)
    out = Path(root) / "installer" / f"AuroraMate_v{version}.iss"
    out.write_text(content, encoding="utf-8")
    return out


def setup_app_version(root: Path = ROOT) -> str:
    """从 installer/setup_app.py 源码里解析 APP_VERSION（不导入 Qt）。"""
    path = Path(root) / "installer" / "setup_app.py"
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    if "_read_app_version" in text or "read_version" in text:
        return read_version(root)
    m = re.search(r'^APP_VERSION\s*=\s*["\']([^"\']+)["\']', text, re.M)
    return m.group(1) if m else ""


def find_issues(root: Path = ROOT) -> list[str]:
    """检查版本相关位置是否一致，返回问题列表（空表示一致）。"""
    root = Path(root)
    issues = []
    try:
        version = read_version(root)
    except ValueError as e:
        return [str(e)]
    brand_path = root / "resources" / "brand.json"
    try:
        brand = json.loads(brand_path.read_text(encoding="utf-8"))
        if brand.get("version") != version:
            issues.append(f"brand.json version={brand.get('version')!r} != VERSION {version!r}")
        expected_text = version_text(version)
        if brand.get("version_text") != expected_text:
            issues.append(
                f"brand.json version_text={brand.get('version_text')!r} != {expected_text!r}"
            )
    except (OSError, json.JSONDecodeError) as e:
        issues.append(f"无法读取 brand.json：{e}")
    setup_ver = setup_app_version(root)
    if setup_ver != version:
        issues.append(f"setup_app.py 版本={setup_ver!r} != VERSION {version!r}")
    pattern = re.compile(r"AuroraMate_v(\d+(?:\.\d+)+)_(?:Setup\.exe|Windows\.zip)")
    for name in ("README.md", "README_EN.md"):
        path = root / name
        if path.is_file():
            found = set(pattern.findall(path.read_text(encoding="utf-8")))
            stale = sorted(v for v in found if v != version)
            if stale:
                issues.append(f"{name} 下载链接版本={'/'.join(stale)} != VERSION {version!r}")
    return issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AuroraMate 版本号同步工具")
    parser.add_argument("--check", action="store_true", help="检查各处版本号是否一致")
    parser.add_argument("--sync", action="store_true", help="把 VERSION 同步到 brand.json")
    parser.add_argument("--bump", action="store_true", help="小版本 +1 并同步")
    parser.add_argument("--part", choices=("minor", "patch", "major"), default="minor")
    parser.add_argument("--render-iss", action="store_true", help="渲染当前版本的 iss 脚本")
    parser.add_argument("--source-dir", default="", help="iss 使用的打包产物相对目录")
    args = parser.parse_args(argv)

    if args.check:
        issues = find_issues()
        if issues:
            print("版本号不一致：")
            for issue in issues:
                print(" -", issue)
            return 1
        print("版本号一致：", read_version())
        return 0
    if args.bump:
        print("新版本：", bump_version(part=args.part))
        return 0
    if args.sync:
        print("已同步版本：", sync_version())
        return 0
    if args.render_iss:
        version = read_version()
        source_dir = args.source_dir or f"..\\dist_v{version.replace('.', '')}\\AuroraMate"
        out = write_iss(version, source_dir)
        print("已生成：", out)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
