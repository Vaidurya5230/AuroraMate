"""AuroraMate 一键发布脚本。

把发布流程串成一条命令（每一步都可以单独跳过，方便排错）：

    版本同步/烘焙启动画面 → 全量测试 → PyInstaller 打包 → 产物检查
    → Inno Setup 安装器 → 便携版 zip → SHA-256 校验清单 →（可选）上传 GitHub Release

安全约定：
- 默认只做本地步骤，**不会上传**；上传必须显式加 `--upload` 且提供环境变量 GITHUB_TOKEN。
- 默认递增小版本号（与项目约定一致：重新打包自动 +1 小版本），
  可用 `--no-bump` 保持当前版本，或 `--version 0.8` 显式指定目标版本。
- `--dry-run` 只打印计划，不修改任何文件。

用法示例：
    python tools/release.py --dry-run
    python tools/release.py --skip-tests --no-bump
    python tools/release.py --upload --notes installer/RELEASE_NOTES_v0.9.md
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import version_sync  # noqa: E402

DEFAULT_REPO = "Vaidurya5230/AuroraMate"


# ---------- 基础工具 ----------

def version_tag(version: str) -> str:
    """0.7 -> 07，0.6.1 -> 061；用于 dist_v07 这类目录名。"""
    return version.replace(".", "")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums(files: list[Path], out_path: Path) -> list[tuple[str, str]]:
    """写 SHA256SUMS 清单，返回 [(文件名, sha256)]。"""
    lines = []
    entries = []
    for path in files:
        digest = sha256_file(path)
        entries.append((path.name, digest))
        lines.append(f"{digest}  {path.name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entries


def make_portable_zip(dist_dir: Path, out_zip: Path) -> Path:
    """把 one-folder 产物压成便携版 zip（顶层目录 AuroraMate/）。"""
    dist_dir = Path(dist_dir)
    exe = dist_dir / "AuroraMate.exe"
    resources = dist_dir / "_internal" / "resources"
    if not exe.is_file():
        raise FileNotFoundError(f"找不到 exe：{exe}")
    for name in ("splash.png", "app_icon.png", "brand.json"):
        if not (resources / name).is_file():
            raise FileNotFoundError(f"资源未打包：{resources / name}")
    if not (resources / "lensfun").is_dir() or not list((resources / "lensfun").glob("*.xml")):
        raise FileNotFoundError(f"内置镜头库未打包：{resources / 'lensfun'}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _dirs, files in os.walk(dist_dir):
            for name in files:
                path = os.path.join(root, name)
                arcname = os.path.join("AuroraMate", os.path.relpath(path, dist_dir))
                zf.write(path, arcname)
                count += 1
    if count == 0:
        raise RuntimeError("打包目录为空，无法生成便携版")
    return out_zip


def find_iscc() -> Path | None:
    """定位 Inno Setup 编译器 ISCC.exe。"""
    candidates = [
        os.environ.get("ISCC", ""),
        r"E:\Inno Setup 6\ISCC.exe",
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        r"C:\Program Files\Inno Setup 6\ISCC.exe",
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item)
    which = shutil.which("ISCC.exe") or shutil.which("iscc")
    return Path(which) if which else None


def bake_splash() -> None:
    """用 samples/make_brand.py 按 brand.json 重新生成启动画面。"""
    script = ROOT / "samples" / "make_brand.py"
    spec = importlib.util.spec_from_file_location("aurora_make_brand", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.make_splash()


def run_step(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


# ---------- GitHub Release 上传（仅在 --upload 时使用） ----------

def _github_request(method: str, url: str, token: str, data: bytes | None = None,
                    content_type: str = "application/json"):
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "AuroraMate-Release")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data is not None:
        req.add_header("Content-Type", content_type)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read()
            return resp.status, (json.loads(body) if body else None)
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            payload = json.loads(body) if body else None
        except json.JSONDecodeError:
            payload = {"message": body.decode("utf-8", "replace")[:500]}
        return e.code, payload


def create_or_get_release(repo: str, tag: str, title: str, body: str, token: str) -> dict:
    api = f"https://api.github.com/repos/{repo}"
    status, payload = _github_request("GET", f"{api}/releases/tags/{tag}", token)
    if status == 200 and isinstance(payload, dict):
        # 已存在：更新说明
        status, payload = _github_request(
            "PATCH", f"{api}/releases/{payload['id']}", token,
            json.dumps({"name": title, "body": body, "tag_name": tag}).encode("utf-8"),
        )
        if status != 200:
            raise RuntimeError(f"更新 Release 失败：{status} {payload}")
        return payload
    status, payload = _github_request(
        "POST", f"{api}/releases", token,
        json.dumps({
            "tag_name": tag, "name": title, "body": body,
            "draft": False, "prerelease": False,
        }).encode("utf-8"),
    )
    if status not in (200, 201):
        raise RuntimeError(f"创建 Release 失败：{status} {payload}")
    return payload


def upload_release_asset(release: dict, token: str, path: Path, name: str | None = None) -> dict:
    """上传资产；同名资产先删掉再传（替换旧文件用）。"""
    name = name or path.name
    upload_url = release["upload_url"].split("{", 1)[0]
    # 删除同名旧资产
    assets_url = release.get("url", "") + "/assets"
    if assets_url:
        status, assets = _github_request("GET", assets_url, token)
        if status == 200 and isinstance(assets, list):
            for asset in assets:
                if asset.get("name") == name:
                    _github_request("DELETE", asset["url"], token)
    url = f"{upload_url}?name={urllib.parse.quote(name)}"
    status, payload = _github_request(
        "POST", url, token, path.read_bytes(), content_type="application/octet-stream"
    )
    if status not in (200, 201):
        raise RuntimeError(f"上传资产 {name} 失败：{status} {payload}")
    return payload


def verify_asset_sha256(url: str, expected: str, token: str = "") -> bool:
    """下载远端资产并比对 SHA-256（用于上传后校验）。"""
    req = urllib.request.Request(url, method="GET")
    req.add_header("User-Agent", "AuroraMate-Release")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=300) as resp:
        for chunk in iter(lambda: resp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected.lower()


# ---------- 主流程 ----------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="AuroraMate 一键发布流程")
    parser.add_argument("--version", default="", help="显式指定目标版本（默认自动递增小版本）")
    parser.add_argument("--no-bump", action="store_true", help="不递增版本，沿用 VERSION")
    parser.add_argument("--skip-tests", action="store_true", help="跳过单元测试")
    parser.add_argument("--skip-build", action="store_true", help="跳过 PyInstaller 打包（复用已有 dist）")
    parser.add_argument("--skip-installer", action="store_true", help="跳过 Inno Setup 安装器")
    parser.add_argument("--skip-portable", action="store_true", help="跳过便携版 zip")
    parser.add_argument("--upload", action="store_true", help="上传资产到 GitHub Release（需 GITHUB_TOKEN）")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPO", DEFAULT_REPO))
    parser.add_argument("--notes", default="", help="Release 说明文件（默认 installer/RELEASE_NOTES_v<版本>.md）")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    errors = version_sync.find_issues()
    if args.version:
        if not version_sync.is_valid_version(args.version):
            print(f"[错误] 非法版本号：{args.version}")
            return 2
        target_version = args.version
    elif args.no_bump:
        target_version = version_sync.read_version()
    else:
        current = version_sync.read_version()
        parts = [int(x) for x in current.split(".")]
        parts[1] += 1
        parts = parts[:2] + ([0] if len(current.split(".")) >= 3 else [])
        target_version = ".".join(str(x) for x in parts)
    if errors and not args.version and not args.no_bump:
        print("[提示] 当前仓库版本号存在不一致（发布时会自动同步）：", "；".join(errors))

    tag = version_tag(target_version)
    dist_root = ROOT / f"dist_v{tag}"
    dist_dir = dist_root / "AuroraMate"
    output_dir = ROOT / "installer" / "output"
    setup_exe = output_dir / f"AuroraMate_v{target_version}_Setup.exe"
    portable_zip = ROOT / f"AuroraMate_v{target_version}_Windows.zip"
    notes_path = Path(args.notes) if args.notes else (
        ROOT / "installer" / f"RELEASE_NOTES_v{target_version}.md"
    )
    steps = [
        f"版本：{version_sync.read_version()} → {target_version}（同步 brand.json 并烘焙启动画面）",
        "测试：全量 unittest（离屏）" + ("（跳过）" if args.skip_tests else ""),
        f"打包：PyInstaller → {dist_root.relative_to(ROOT)}" + ("（跳过）" if args.skip_build else ""),
        f"检查：tools/check_build.py --dist {dist_dir.relative_to(ROOT)}",
        f"安装器：render iss + ISCC → {setup_exe.relative_to(ROOT)}" + ("（跳过）" if args.skip_installer else ""),
        f"便携版：{portable_zip.name}" + ("（跳过）" if args.skip_portable else ""),
        f"校验：SHA-256 清单 → installer/output/SHA256SUMS_v{target_version}.txt",
        f"上传：{'启用 → GitHub Release ' + args.repo if args.upload else '未启用（需 --upload）'}",
    ]
    print("发布计划：")
    for i, step in enumerate(steps, 1):
        print(f"  {i}. {step}")
    if args.dry_run:
        print("（dry-run，未执行任何改动）")
        return 0

    # 1. 版本与启动画面
    version_sync.write_version(target_version)
    print(f"[1/7] 版本已同步为 {target_version}")
    bake_splash()
    print("[1/7] 启动画面已按新版本号烘焙")

    # 2. 测试
    if not args.skip_tests:
        print("[2/7] 运行全量测试...")
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        run_step([sys.executable, "-m", "unittest", "discover", "-s", "tests"], env=env)
    else:
        print("[2/7] 跳过测试")

    # 3. PyInstaller
    if not args.skip_build:
        print(f"[3/7] PyInstaller 打包到 {dist_root} ...")
        if dist_root.exists():
            shutil.rmtree(dist_root)
        run_step([
            sys.executable, "-m", "PyInstaller", "AuroraMate.spec", "--noconfirm",
            "--distpath", str(dist_root), "--workpath", str(ROOT / f"build_v{tag}"),
        ])
    else:
        print("[3/7] 跳过打包")

    # 4. 产物检查
    print("[4/7] 检查构建产物...")
    run_step([sys.executable, "tools/check_build.py", "--dist", str(dist_dir)])

    artifacts: list[Path] = []

    # 5. 安装器
    if not args.skip_installer:
        print("[5/7] 生成 Inno Setup 安装器...")
        iss_path = version_sync.write_iss(target_version, f"..\\dist_v{tag}\\AuroraMate")
        iscc = find_iscc()
        if iscc is None:
            print("[错误] 找不到 ISCC.exe，请安装 Inno Setup 6 或设置环境变量 ISCC")
            return 1
        run_step([str(iscc), str(iss_path)])
        if setup_exe.is_file():
            artifacts.append(setup_exe)
        else:
            print(f"[警告] 未找到预期安装器：{setup_exe}")
    else:
        print("[5/7] 跳过安装器")
        if setup_exe.is_file():
            artifacts.append(setup_exe)

    # 6. 便携版
    if not args.skip_portable:
        print(f"[6/7] 生成便携版 {portable_zip.name} ...")
        make_portable_zip(dist_dir, portable_zip)
        artifacts.append(portable_zip)
    else:
        print("[6/7] 跳过便携版")

    # 7. SHA-256 清单
    print("[7/7] 生成 SHA-256 校验清单...")
    existing = [p for p in artifacts if p.is_file()]
    if not existing:
        print("[错误] 没有任何可校验的产物")
        return 1
    checksum_file = output_dir / f"SHA256SUMS_v{target_version}.txt"
    entries = write_checksums(existing, checksum_file)
    for name, digest in entries:
        print(f"      {digest}  {name}")

    # 8. 可选上传
    if args.upload:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not token:
            print("[错误] 启用 --upload 需要设置环境变量 GITHUB_TOKEN")
            return 1
        if notes_path.is_file():
            body = notes_path.read_text(encoding="utf-8")
        else:
            body = f"# AuroraMate v{target_version}\n\n自动发布。"
            print(f"[提示] 未找到说明文件 {notes_path}，使用简短说明")
        title = f"AuroraMate v{target_version}"
        release = create_or_get_release(args.repo, f"v{target_version}", title, body, token)
        # 校验清单也一并上传，方便下载后核对安装包/便携版的 SHA-256
        upload_files = existing + ([checksum_file] if checksum_file.is_file() else [])
        for path in upload_files:
            print(f"[上传] {path.name} ...")
            asset = upload_release_asset(release, token, path)
            url = asset.get("browser_download_url", "")
            remote_digest = sha256_file(path)
            if url:
                try:
                    if not verify_asset_sha256(url, remote_digest):
                        print(f"[警告] 远端校验不一致：{path.name}")
                        return 1
                    print(f"[上传] 校验通过：{path.name}")
                except Exception as e:
                    print(f"[警告] 远端校验跳过（{e}）：{path.name}")
        print(f"[完成] 已发布 v{target_version}：https://github.com/{args.repo}/releases/tag/v{target_version}")
    else:
        print(f"[完成] 本地发布产物已就绪（未上传；如需上传加 --upload）")

    return 0


if __name__ == "__main__":
    sys.exit(main())
