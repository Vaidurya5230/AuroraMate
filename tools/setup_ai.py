"""一键启用 AuroraMate 的 AI 功能（Windows 源码版）。

自动完成：
1. 找到或创建 .venv 虚拟环境、找到 uv 包管理器
2. 检测 NVIDIA 显卡，安装 GPU 版或 CPU 版 onnxruntime
3. 下载 LaMa（AI 消除 / 扩图）、Real-ESRGAN x4plus（AI 超分）、SCUNet（AI 降噪）与 Depth Anything V2 Small（镜头模糊的景深估算）模型并校验 SHA-256
4. 验证 CUDA 是否真的可用；不可用时自动退回 CPU 版并提示

用法（双击根目录「一键启用 AI.bat」即可）：
    .venv/Scripts/python.exe tools/setup_ai.py           # 装核心推理依赖 + 模型
    .venv/Scripts/python.exe tools/setup_ai.py --full    # 额外装 AI 选区所需的 torch/SAM/YOLO
    .venv/Scripts/python.exe tools/setup_ai.py --cpu     # 强制使用 CPU 版
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "ai", "models")
VENV = os.path.join(ROOT, ".venv")
PY_EXE = os.path.join(VENV, "Scripts", "python.exe")
MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

# 四个 ONNX 模型的镜像地址与官方校验值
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


def log(message: str):
    print(message, flush=True)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    candidates = [
        os.path.join(os.path.expanduser("~"), ".local", "bin", "uv.exe"),
        os.path.join(os.environ.get("APPDATA", ""), "uv", "uv.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "uv", "uv.exe"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def ensure_python(uv: str | None) -> str:
    if os.path.isfile(PY_EXE):
        return PY_EXE
    if not uv:
        raise RuntimeError(
            "找不到 .venv 虚拟环境，也没找到 uv。请先安装 uv：\n"
            "powershell -ExecutionPolicy Bypass -Command "
            "\"irm https://astral.sh/uv/install.ps1 | iex\"\n"
            "然后重新运行本脚本。"
        )
    log("没有 .venv，正在用 uv 创建虚拟环境...")
    subprocess.run([uv, "venv", VENV], cwd=ROOT, check=True)
    # 基础依赖（主程序需要）
    subprocess.run(
        [uv, "pip", "install", "--python", PY_EXE, "--index-url", MIRROR,
         "-r", os.path.join(ROOT, "requirements.txt")],
        cwd=ROOT, check=True,
    )
    return PY_EXE


def run_pip(uv: str | None, py: str, packages: list[str], requirement: str | None = None):
    """优先用 uv + 清华镜像安装；失败退回官方源 / pip。"""
    cmd = [uv, "pip", "install", "--python", py, "--index-url", MIRROR] if uv else [py, "-m", "pip", "install"]
    if requirement:
        cmd += ["-r", requirement]
    cmd += packages
    log("安装依赖：" + " ".join(packages + ([requirement] if requirement else [])))
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        return
    except subprocess.CalledProcessError:
        log("镜像安装失败，改用默认源重试...")
    fallback = [uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]
    if requirement:
        fallback += ["-r", requirement]
    fallback += packages
    subprocess.run(fallback, cwd=ROOT, check=True)


def read_ai_packages() -> list[str]:
    """读取 ai/requirements.txt 中除 onnxruntime 之外的依赖（避免覆盖已选定的 GPU/CPU 版）。"""
    path = os.path.join(ROOT, "ai", "requirements.txt")
    packages = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line and not line.lower().startswith("onnxruntime"):
                packages.append(line)
    return packages


def has_nvidia_gpu() -> bool:
    """有 nvidia-smi 且能正常输出即认为有 NVIDIA 显卡。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15
        )
        return result.returncode == 0 and "GPU 0" in result.stdout
    except Exception:
        return False


def check_cuda_ort(py: str) -> bool:
    """真正探测 onnxruntime 是否列出 CUDAExecutionProvider。"""
    code = (
        "import onnxruntime as ort; "
        "p = ort.get_available_providers(); "
        "print('CUDAExecutionProvider' in p); "
        "print('providers:', ', '.join(p))"
    )
    try:
        out = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            return False
        lines = out.stdout.strip().splitlines()
        log("onnxruntime " + (lines[1] if len(lines) > 1 else ""))
        return lines and lines[0].strip() == "True"
    except Exception:
        return False


def download_model(name: str, spec: dict, overwrite: bool = False) -> bool:
    """下载并校验单个模型；已存在且校验通过则跳过。"""
    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, name)
    expected = spec["sha256"]

    if not overwrite and os.path.isfile(dest):
        got = sha256_file(dest)
        if got == expected:
            log(f"[已就绪] {name}（校验通过）")
            return True
        log(f"[校验不符] {name}，将重新下载")

    tmp = dest + ".part"
    for url in spec["urls"]:
        log(f"下载 {name}（约 {spec['size_mb']} MB）：{url.split('/')[2]}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AuroraMate-setup"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length", 0))
                done = 0
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
                    done += len(block)
                    if total and done % (16 << 20) < (1 << 20):
                        log(f"  {done / 1048576:.0f} / {total / 1048576:.0f} MB")
            if total and done != total:
                log("  下载不完整，换下一个源")
                continue
            got = sha256_file(tmp)
            if got != expected:
                log(f"  SHA-256 不匹配（{got[:12]}...），换下一个源")
                continue
            os.replace(tmp, dest)
            log(f"[完成] {name}，耗时 {time.time() - t0:.1f} 秒，SHA-256 校验通过")
            return True
        except Exception as e:
            log(f"  下载失败：{e}")
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    log(f"[失败] {name} 下载未完成，可稍后重跑本脚本或按 ai/README.md 手动下载")
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="一键启用 AuroraMate AI 功能")
    parser.add_argument("--full", action="store_true",
                        help="同时安装 AI 选区所需的 torch / SAM / YOLO 等重依赖")
    parser.add_argument("--cpu", action="store_true", help="强制安装 CPU 版 onnxruntime")
    parser.add_argument("--skip-models", action="store_true", help="只装依赖，不下载模型")
    args = parser.parse_args(argv)

    log("=== AuroraMate 一键启用 AI ===")
    uv = find_uv()
    log("包管理器：" + (uv if uv else "未找到 uv，将使用 pip"))
    py = ensure_python(uv)
    log("Python：" + py)

    gpu = has_nvidia_gpu() and not args.cpu
    log("NVIDIA 显卡：" + ("检测到" if gpu else "未检测到或已指定 --cpu"))

    # 1. 推理依赖（消除 / 超分 / 扩图只需 onnxruntime）
    pkg = "onnxruntime-gpu>=1.16" if gpu else "onnxruntime>=1.16"
    try:
        run_pip(uv, py, [pkg])
    except subprocess.CalledProcessError as e:
        if gpu:
            log("GPU 版安装失败，自动退回 CPU 版 onnxruntime...")
            try:
                run_pip(uv, py, ["onnxruntime>=1.16"])
                gpu = False
            except subprocess.CalledProcessError:
                raise e
        else:
            raise

    # 2. 验证 CUDA 是否真能用；不行就换 CPU 版
    if gpu and not check_cuda_ort(py):
        log("CUDA 执行提供程序不可用，自动切换到 CPU 版 onnxruntime...")
        # 先卸 GPU 版再装 CPU 版，避免两个包冲突
        if uv:
            subprocess.run([uv, "pip", "uninstall", "--python", py, "onnxruntime-gpu"], check=False)
        else:
            subprocess.run([py, "-m", "pip", "uninstall", "-y", "onnxruntime-gpu"], check=False)
        run_pip(uv, py, ["onnxruntime>=1.16"])
        gpu = False

    # 3. AI 选区的重依赖（可选）
    if args.full:
        run_pip(uv, py, read_ai_packages())

    # 4. 下载模型
    ok = True
    if not args.skip_models:
        for name, spec in MODELS.items():
            ok = download_model(name, spec) and ok

    log("=== 结果 ===")
    log("推理模式：" + ("GPU (CUDA)" if gpu else "CPU"))
    if args.full:
        log("AI 选区依赖：已安装")
    else:
        log("AI 选区依赖：未安装（AI 消除/超分/扩图不受影响；需要 AI 选区请加 --full）")
    if ok:
        log("全部就绪！现在打开 AuroraMate，右侧「AI 功能」页即可使用。")
    else:
        log("部分模型未就绪，请检查网络后重新运行本脚本。")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"配置失败：{exc}")
        sys.exit(1)
