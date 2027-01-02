"""构建产物检查（CI / 发布前校验）。

检查内容：
1. 源码各处版本号一致（tools.version_sync）
2. 打包目录结构完整：AuroraMate.exe、_internal/resources/{splash.png,app_icon.png,brand.json}、
   _internal/VERSION 与仓库 VERSION 一致
3. PYZ 模块清单：必须含 ai.* 引擎模块，不得误打入 onnxruntime / torch / cv2 / matplotlib
4. 体积上限（默认 600 MB，防止再次误打包深度学习依赖）
5. 离屏启动冒烟：以 AURORAMATE_SMOKE_TEST 启动 exe，等待其自动退出且退出码为 0

用法：
    python tools/check_build.py [--dist dist/AuroraMate] [--skip-smoke]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import version_sync  # noqa: E402

REQUIRED_MODULES = ("ai", "ai.inpaint_engine", "ai.upscale_engine",
                    "ai.outpaint_engine", "ai.denoise_engine")
FORBIDDEN_MODULES = ("onnxruntime", "torch", "torchvision", "torchaudio",
                     "cv2", "matplotlib")
MAX_DIST_MB = 600.0


def _dir_size_mb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total / (1024 * 1024)


def inspect_pyz_modules(exe_path: Path) -> list[str]:
    """读取 exe 内 PYZ 归档，返回模块名列表。"""
    from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader

    archive = CArchiveReader(str(exe_path))
    data = archive.extract("PYZ.pyz")
    if not data:
        raise RuntimeError("exe 中找不到 PYZ.pyz")
    with tempfile.TemporaryDirectory() as tmp:
        pyz_path = Path(tmp) / "PYZ.pyz"
        pyz_path.write_bytes(data)
        reader = ZlibArchiveReader(str(pyz_path))
        return list(reader.toc)


def check_dist(dist_dir: Path, skip_smoke: bool = False) -> list[str]:
    errors: list[str] = []
    exe = dist_dir / "AuroraMate.exe"
    internal = dist_dir / "_internal"
    if not exe.is_file():
        return [f"找不到 exe：{exe}"]

    expected_version = version_sync.read_version()
    version_file = internal / "VERSION"
    if not version_file.is_file():
        errors.append(f"缺少打包后的 VERSION 文件：{version_file}")
    elif version_file.read_text(encoding="utf-8").strip() != expected_version:
        errors.append(
            f"打包内 VERSION={version_file.read_text(encoding='utf-8').strip()!r} "
            f"!= 仓库 {expected_version!r}（需重新打包）"
        )

    for rel in ("resources/splash.png", "resources/app_icon.png", "resources/brand.json"):
        if not (internal / rel).is_file():
            errors.append(f"缺少资源文件：_internal/{rel}")
    lensfun_dir = internal / "resources" / "lensfun"
    if not lensfun_dir.is_dir() or not list(lensfun_dir.glob("*.xml")):
        errors.append(f"缺少内置镜头库：_internal/resources/lensfun/*.xml")
    brand_path = internal / "resources" / "brand.json"
    if brand_path.is_file():
        try:
            brand = json.loads(brand_path.read_text(encoding="utf-8"))
            if brand.get("version") != expected_version:
                errors.append(
                    f"打包内 brand.json 版本={brand.get('version')!r} != {expected_version!r}"
                )
        except json.JSONDecodeError as e:
            errors.append(f"打包内 brand.json 损坏：{e}")

    try:
        modules = inspect_pyz_modules(exe)
    except Exception as e:
        errors.append(f"读取 PYZ 模块清单失败：{e}")
        modules = []
    if modules:
        roots = {name.split(".")[0] for name in modules}
        for req in REQUIRED_MODULES:
            if req not in modules:
                errors.append(f"PYZ 缺少必要模块：{req}")
        for bad in FORBIDDEN_MODULES:
            if bad in roots:
                errors.append(f"PYZ 不应包含模块：{bad}")

    size_mb = _dir_size_mb(dist_dir)
    if size_mb > MAX_DIST_MB:
        errors.append(f"打包目录体积 {size_mb:.1f} MB 超过上限 {MAX_DIST_MB:.0f} MB，可能误打包了大依赖")

    if not skip_smoke and not errors:
        ok, message = _smoke_launch(exe)
        if not ok:
            errors.append(message)
    return errors


def _smoke_launch(exe: Path, timeout: float = 90.0) -> tuple[bool, str]:
    """离屏启动 exe 并等待自动退出；同时确认日志写入启动记录。"""
    with tempfile.TemporaryDirectory(prefix="auroramate_smoke_") as tmp:
        env = dict(os.environ)
        env.update({
            "QT_QPA_PLATFORM": "offscreen",
            "AURORAMATE_SMOKE_TEST": "1500",
            "AURORAMATE_LOG_DIR": os.path.join(tmp, "logs"),
            "AURORAMATE_SETTINGS_FILE": os.path.join(tmp, "settings.ini"),
            "AURORAMATE_AI_DIR": os.path.join(tmp, "ai"),
        })
        started = time.time()
        try:
            proc = subprocess.run(
                [str(exe)], env=env, cwd=str(exe.parent),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"启动冒烟超时（>{timeout:.0f}s）"
        elapsed = time.time() - started
        if proc.returncode != 0:
            tail = (proc.stderr or b"").decode("utf-8", "replace")[-500:]
            return False, f"启动冒烟失败：退出码 {proc.returncode} {tail}"
        log_path = os.path.join(tmp, "logs", "auroramate.log")
        if os.path.isfile(log_path):
            text = open(log_path, encoding="utf-8", errors="replace").read()
            if "启动" not in text:
                return False, "启动冒烟日志中没有启动记录"
        return True, f"启动冒烟通过（{elapsed:.1f}s 后自动退出）"


def find_latest_dist() -> Path | None:
    candidates = sorted(ROOT.glob("dist_v*/AuroraMate"), key=lambda p: p.stat().st_mtime)
    if candidates:
        return candidates[-1]
    default = ROOT / "dist" / "AuroraMate"
    return default if default.is_dir() else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AuroraMate 构建产物检查")
    parser.add_argument("--dist", default="", help="打包目录（默认最新 dist_v*/AuroraMate 或 dist/AuroraMate）")
    parser.add_argument("--skip-smoke", action="store_true", help="跳过 exe 启动冒烟测试")
    args = parser.parse_args(argv)

    issues = version_sync.find_issues()
    for issue in issues:
        print("[版本]", issue)

    dist = Path(args.dist) if args.dist else find_latest_dist()
    if dist is None:
        print("[错误] 找不到打包目录，请先运行 PyInstaller")
        return 1
    if not dist.is_absolute():
        dist = (ROOT / dist).resolve()
    print(f"[检查] 目录：{dist}")
    errors = check_dist(dist, skip_smoke=args.skip_smoke)
    if issues or errors:
        for err in errors:
            print("[失败]", err)
        return 1
    print(f"[通过] 版本 {version_sync.read_version()}，结构、模块与启动检查全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
