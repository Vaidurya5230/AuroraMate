"""打包版「一键安装 AI 功能」：在软件内下载 onnxruntime 与四个模型（含镜头模糊用的深度模型）。

打包版没有 Python 环境和 pip，因此不走 setup_ai.py，而是：
1. 从清华镜像（失败换 PyPI）找到匹配当前 Python 版本的 onnxruntime CPU 版 wheel；
2. 校验 SHA-256 后解压到 `%LOCALAPPDATA%\\AuroraMate\\ai\\runtime\\`，加入 sys.path；
3. 按 `ai.env_paths.models_dir()` 下载并校验三个 ONNX 模型到 `...\\ai\\models\\`。

纯下载/校验逻辑不依赖 Qt，便于单元测试；`AIInstallWorker` 供界面后台线程调用。
打包版固定使用 CPU 版 onnxruntime（GPU 版还需要 CUDA/cuDNN 运行库，体积过大）。
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from PySide6.QtCore import QThread, Signal

from ai.env_paths import (
    activate_runtime,
    ai_data_dir,
    models_dir,
    onnxruntime_ready,
    runtime_dir,
)


class InstallCancelled(Exception):
    """用户取消安装；已下载的 .part 文件保留，下次点击可继续。"""

# 四个 ONNX 模型的镜像地址与官方校验值（与 tools/setup_ai.py 保持一致）
MODELS = {
    "lama_fp32.onnx": {
        "sha256": "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        "size_mb": 199,
        "urls": [
            "https://hf-mirror.com/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx?download=true",
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx?download=true",
        ],
    },
    "realesrgan_x4plus.onnx": {
        "sha256": "1c0fc21d1d6d7df7f39c1fa23c73138a87a01ea0b3ac56ebd0ea943e62e12800",
        "size_mb": 64,
        "urls": [
            "https://hf-mirror.com/anakhiu/realesrgan-onnx/resolve/main/realesrgan_x4plus.onnx?download=true",
            "https://huggingface.co/anakhiu/realesrgan-onnx/resolve/main/realesrgan_x4plus.onnx?download=true",
        ],
    },
    "scunet_color_real_psnr.onnx": {
        "sha256": "491954851e54f935009918d5ccd4dde2d22e930da3c251877ebdafa2c204bcf9",
        "size_mb": 70,
        "urls": [
            "https://hf-mirror.com/Rennart/RennartDenoise-onnx/resolve/main/denoise/scunet_color_real_psnr.onnx?download=true",
            "https://huggingface.co/Rennart/RennartDenoise-onnx/resolve/main/denoise/scunet_color_real_psnr.onnx?download=true",
        ],
    },
    "depth_anything_v2_small.onnx": {
        "sha256": "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        "size_mb": 95,
        "urls": [
            "https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx?download=true",
            "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx?download=true",
        ],
    },
}

# onnxruntime 的 simple 索引（清华镜像优先，失败换官方）
ONNX_INDEX_URLS = (
    "https://pypi.tuna.tsinghua.edu.cn/simple/onnxruntime/",
    "https://pypi.org/simple/onnxruntime/",
)

_ANCHOR_RE = re.compile(r'<a\s[^>]*href="([^"]+)"[^>]*>([^<]*)</a>', re.I)
_WHEEL_RE = re.compile(r"^onnxruntime-(\d+(?:\.\d+)*)-cp(\d+)-cp\2-win_amd64\.whl$")


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def pick_onnxruntime_wheel(html: str, index_url: str, python_tag: str | None = None):
    """从 simple 索引页面里选出匹配当前 Python 的最高版本 wheel。

    返回 {"filename", "url", "sha256", "version"}；找不到返回 None。
    只接受带 #sha256= 校验值的链接，避免无法校验完整性。
    """
    tag = python_tag or _python_tag()
    best = None
    best_ver = None
    for href, _text in _ANCHOR_RE.findall(html):
        url, _, fragment = href.partition("#")
        filename = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        match = _WHEEL_RE.match(filename)
        if not match or f"cp{match.group(2)}" != tag:
            continue
        digest = ""
        if fragment.startswith("sha256="):
            digest = fragment[len("sha256="):].strip().lower()
        if len(digest) != 64:
            continue
        version = tuple(int(p) for p in match.group(1).split("."))
        if best_ver is None or version > best_ver:
            best_ver = version
            best = {
                "filename": filename,
                "url": urllib.parse.urljoin(index_url, url),
                "sha256": digest,
                "version": match.group(1),
            }
    return best


def _fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "AuroraMate-installer"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "ignore")


def download_file(url: str, dest: str, expected_sha: str,
                  on_progress=None, timeout: int = 90, should_cancel=None):
    """流式下载到 .part 临时文件，校验 SHA-256 后替换到目标路径。

    支持断点续传：发现已有 .part 时用 HTTP Range 从断点继续；服务器不支持
    Range（返回 200）时自动从头重下。取消或网络中断时保留 .part，下次继续；
    SHA-256 不匹配才删除 .part。
    """
    tmp = dest + ".part"
    part_size = os.path.getsize(tmp) if os.path.exists(tmp) else 0

    headers = {"User-Agent": "AuroraMate-installer"}
    if part_size > 0:
        headers["Range"] = f"bytes={part_size}-"
    req = urllib.request.Request(url, headers=headers)

    try:
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 416 and part_size > 0:
                # 断点已经超过文件长度：.part 不可信，从头重下
                os.remove(tmp)
                return download_file(url, dest, expected_sha, on_progress=on_progress,
                                     timeout=timeout, should_cancel=should_cancel)
            raise

        with resp:
            status = getattr(resp, "status", 200) or 200
            if part_size > 0 and status == 206:
                mode = "ab"
                content_range = resp.headers.get("Content-Range", "")
                total = 0
                if "/" in content_range:
                    try:
                        total = int(content_range.rsplit("/", 1)[1])
                    except ValueError:
                        total = 0
                done = part_size
            else:
                # 服务器不支持续传：丢弃旧 .part 从头开始
                part_size = 0
                mode = "wb"
                done = 0
                total = int(resp.headers.get("Content-Length") or 0)
            if on_progress:
                on_progress(done, total)
            with open(tmp, mode) as out:
                while True:
                    if should_cancel and should_cancel():
                        raise InstallCancelled()
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    done += len(block)
                    if on_progress:
                        on_progress(done, total)

        if total and done != total:
            raise IOError("下载不完整，可稍后继续")
        if expected_sha and sha256_file(tmp) != expected_sha:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise ValueError("SHA-256 校验不通过")
        os.replace(tmp, dest)
    except InstallCancelled:
        raise  # 保留 .part，交给下次续传
    except Exception:
        raise  # 网络错误同样保留 .part；校验失败已在上方删除


def extract_zip_safe(archive: str, dest: str):
    """把 zip 解压到 dest，拒绝任何越出目标目录的路径。"""
    dest_abs = os.path.abspath(dest)
    os.makedirs(dest_abs, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            target = os.path.abspath(os.path.join(dest_abs, name))
            if os.path.commonpath([dest_abs, target]) != dest_abs:
                raise ValueError(f"压缩包包含非法路径：{name}")
        zf.extractall(dest_abs)


def _install_onnxruntime(progress=None, log=None, should_cancel=None):
    """下载并解压 onnxruntime CPU wheel 到运行时目录，返回来源版本号。"""
    log = log or (lambda m: None)
    progress = progress or (lambda p, m: None)

    if should_cancel and should_cancel():
        raise InstallCancelled()

    candidates = []
    for index_url in ONNX_INDEX_URLS:
        if should_cancel and should_cancel():
            raise InstallCancelled()
        try:
            html = _fetch_text(index_url)
        except Exception as e:  # 镜像不可达就换下一个
            log(f"读取索引失败 {index_url}：{e}")
            continue
        wheel = pick_onnxruntime_wheel(html, index_url)
        if wheel:
            candidates.append(wheel)

    if not candidates:
        # 镜像页面解析不到时，直接查官方 PyPI JSON 兜底
        import json
        tag = _python_tag()
        data = json.loads(_fetch_text("https://pypi.org/pypi/onnxruntime/json"))
        ver = data["info"]["version"]
        for f in data.get("urls", []):
            if f["filename"].endswith(f"-{tag}-{tag}-win_amd64.whl"):
                candidates.append({
                    "filename": f["filename"],
                    "url": f["url"],
                    "sha256": f["digests"]["sha256"],
                    "version": ver,
                })
                break
    if not candidates:
        raise RuntimeError(
            f"找不到适配 Python {sys.version_info.major}.{sys.version_info.minor} "
            "的 onnxruntime 安装包，请检查网络后重试。"
        )

    last_err = None
    for wheel in candidates:
        if should_cancel and should_cancel():
            raise InstallCancelled()
        progress(0, f"下载推理依赖 onnxruntime {wheel['version']}...")
        wheel_file = os.path.join(runtime_dir(), wheel["filename"])
        try:
            def _cb(done, total):
                if total:
                    frac = min(1.0, done / total)
                    progress(frac, f"下载推理依赖 onnxruntime {wheel['version']}："
                                    f"{done / 1048576:.1f} / {total / 1048576:.1f} MB")

            log(f"下载 {wheel['filename']}（{wheel['url'].split('/')[2]}）")
            download_file(wheel["url"], wheel_file, wheel["sha256"], on_progress=_cb,
                          should_cancel=should_cancel)
            rt = runtime_dir()
            old = os.path.join(rt, "onnxruntime")
            if os.path.isdir(old):
                import shutil
                shutil.rmtree(old, ignore_errors=True)
            progress(1.0, "解压推理依赖...")
            extract_zip_safe(wheel_file, rt)
            try:
                os.remove(wheel_file)
            except OSError:
                pass
            activate_runtime()
            log(f"onnxruntime {wheel['version']} 安装完成")
            return wheel["version"]
        except InstallCancelled:
            raise
        except Exception as e:
            last_err = e
            log(f"onnxruntime 安装失败：{e}")
            try:
                if os.path.exists(wheel_file):
                    os.remove(wheel_file)
            except OSError:
                pass
    raise RuntimeError(f"onnxruntime 安装失败：{last_err}")


def install_all(progress=None, log=None, force_runtime: bool = False,
                should_cancel=None):
    """安装打包版 AI 所需全部组件；progress(百分比 0~100, 提示文字)。"""
    log = log or (lambda m: None)
    progress = progress or (lambda p, m: None)
    should_cancel = should_cancel or (lambda: False)

    os.makedirs(models_dir(), exist_ok=True)
    os.makedirs(runtime_dir(), exist_ok=True)

    progress(0, "检查推理依赖...")
    if force_runtime or not onnxruntime_ready():
        _install_onnxruntime(
            progress=lambda frac, msg: progress(frac * 15, msg), log=log,
            should_cancel=should_cancel,
        )
    else:
        log("onnxruntime 已就绪，跳过下载")

    if should_cancel():
        raise InstallCancelled()
    if not onnxruntime_ready():
        raise RuntimeError(
            "onnxruntime 安装后仍无法加载，可能是杀毒软件拦截或系统缺少运行库，"
            "请重试或改用便携版。"
        )
    progress(15, "推理依赖已就绪，开始下载模型...")

    total_mb = sum(spec["size_mb"] for spec in MODELS.values())
    done_mb = 0.0
    for name, spec in MODELS.items():
        if should_cancel():
            raise InstallCancelled()
        dest = os.path.join(models_dir(), name)
        if os.path.isfile(dest) and sha256_file(dest) == spec["sha256"]:
            log(f"[已就绪] {name}")
            done_mb += spec["size_mb"]
            progress(15 + 85 * done_mb / total_mb, f"{name} 已就绪")
            continue

        ok = False
        last_err = None
        for url in spec["urls"]:
            if should_cancel():
                raise InstallCancelled()

            def _cb(done, total, _name=name, _base=done_mb, _size=spec["size_mb"]):
                frac = (done / total) if total else 0.0
                mb_done = _base + frac * _size
                progress(
                    15 + 85 * mb_done / total_mb,
                    f"下载 {_name}：{done / 1048576:.0f} / "
                    f"{(total or spec['size_mb'] * 1048576) / 1048576:.0f} MB",
                )

            try:
                log(f"下载 {name}（约 {spec['size_mb']} MB）：{url.split('/')[2]}")
                t0 = time.perf_counter()
                download_file(url, dest, spec["sha256"], on_progress=_cb,
                              should_cancel=should_cancel)
                log(f"[完成] {name}，耗时 {time.perf_counter() - t0:.1f} 秒")
                ok = True
                break
            except InstallCancelled:
                raise
            except Exception as e:
                last_err = e
                log(f"下载失败：{e}")
        if not ok:
            raise RuntimeError(f"模型 {name} 下载失败：{last_err}（请检查网络后重试）")
        done_mb += spec["size_mb"]

    # 完成后逐项复验：模型 SHA-256 与 onnxruntime 可导入
    progress(98, "正在校验已下载的模型...")
    for name, spec in MODELS.items():
        path = os.path.join(models_dir(), name)
        if not os.path.isfile(path) or sha256_file(path) != spec["sha256"]:
            raise RuntimeError(f"模型 {name} 校验未通过，请再次点击按钮重新下载。")
    if not onnxruntime_ready():
        raise RuntimeError("onnxruntime 校验未通过，请再次点击按钮重试。")
    progress(100, "全部就绪")
    return True


class AIInstallWorker(QThread):
    """后台执行打包版的 AI 依赖与模型安装，结果通过信号回到界面线程。"""

    progressChanged = Signal(int, str)
    finishedWithResult = Signal(bool, str)
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel_requested = False

    def cancel(self):
        """请求取消：当前下载块结束后停止，已下载的部分保留以便续传。"""
        self._cancel_requested = True
        self.requestInterruption()

    def _should_cancel(self):
        return self._cancel_requested or self.isInterruptionRequested()

    def run(self):
        try:
            install_all(
                progress=lambda p, m: self.progressChanged.emit(
                    int(max(0, min(100, p))), m
                ),
                should_cancel=self._should_cancel,
            )
            self.finishedWithResult.emit(True, "AI 功能已全部就绪，可以直接使用。")
        except InstallCancelled:
            self.cancelled.emit()
        except Exception as e:
            self.finishedWithResult.emit(False, str(e))
