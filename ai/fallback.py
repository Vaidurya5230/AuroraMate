"""AI 推理的 GPU→CPU 自动降级与中文修复指引。

思路：显卡推理可能在「创建会话成功、真正推理时」才失败（显存不足、
驱动/DLL 不匹配等）。这时不该直接把一大段英文报错丢给用户，而是
自动把引擎切到 CPU 重试一次；仍失败时再给出具体可执行的修复步骤。
"""

from __future__ import annotations

GPU_ERROR_MARKERS = (
    "cuda", "cublas", "cudnn", "tensorrt", "gpu",
    "out of memory", "oom", "memory allocation", "alloc failed",
    "failed to create", "device", "invalid device",
)

CPU_NOTICE = "显卡推理失败，已自动切换到 CPU 继续完成（速度会慢一些）"


def is_gpu_error(exc: BaseException) -> bool:
    """判断异常是否属于显卡/驱动/显存问题，值得降级到 CPU 重试。"""
    text = str(exc).lower()
    return any(marker in text for marker in GPU_ERROR_MARKERS)


def friendly_ai_error(exc: BaseException, *, downgraded: bool = False) -> str:
    """把底层异常转成带具体修复步骤的中文提示。"""
    raw = str(exc).strip()
    low = raw.lower()
    lines = [raw[:500] if raw else type(exc).__name__]

    if isinstance(exc, FileNotFoundError) or "找不到" in raw or "no such file" in low:
        lines.append(
            "修复：双击项目根目录的「一键启用 AI.bat」，自动安装依赖并下载模型；"
            "也可按 ai/README.md 手动下载后放到 ai/models/ 目录。"
        )
    elif "onnxruntime" in low or "dll" in low:
        lines.append(
            "修复：双击项目根目录的「一键启用 AI.bat」重装推理依赖；"
            "若显卡驱动较旧，脚本会自动退回 CPU 版，无需手动折腾 CUDA。"
        )
    elif is_gpu_error(exc):
        if downgraded:
            lines.append(
                "已自动改用 CPU 仍然失败：可能是系统内存不足或模型文件损坏。"
                "建议关闭其它大型程序后重试，或运行「一键启用 AI.bat」重新校验模型。"
            )
        else:
            lines.append(
                "显卡推理出错。程序会尝试自动切换到 CPU 重试；"
                "若仍失败，请运行「一键启用 AI.bat」修复环境。"
            )
    else:
        lines.append(
            "可双击项目根目录的「一键启用 AI.bat」检查依赖与模型，"
            "或查看 ai/README.md 的对应说明。"
        )
    return "\n\n".join(lines)


def run_with_cpu_fallback(engine, call):
    """执行 call()；若因显卡问题失败，把 engine 切到 CPU 重试一次。

    返回 (结果, 是否发生过降级)。仍失败时抛出带修复指引的 RuntimeError。
    """
    try:
        return call(), False
    except Exception as first:
        if not is_gpu_error(first) or not hasattr(engine, "set_force_cpu"):
            raise RuntimeError(friendly_ai_error(first)) from first
        try:
            engine.set_force_cpu(True)
        except Exception:
            raise RuntimeError(friendly_ai_error(first)) from first
        try:
            return call(), True
        except Exception as second:
            raise RuntimeError(friendly_ai_error(second, downgraded=True)) from second
