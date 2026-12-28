"""AI 推理 GPU→CPU 自动降级与中文修复指引测试。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.fallback import (  # noqa: E402
    CPU_NOTICE,
    friendly_ai_error,
    is_gpu_error,
    run_with_cpu_fallback,
)


class DummyEngine:
    def __init__(self, failures=0):
        self.failures = failures
        self.force_cpu = False
        self.calls = 0

    def set_force_cpu(self, enabled=True):
        self.force_cpu = bool(enabled)

    def call(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("CUDA out of memory: cublasLt64_13.dll failed to load")
        return "ok"


class FallbackTests(unittest.TestCase):
    def test_gpu_error_markers(self):
        self.assertTrue(is_gpu_error(RuntimeError("CUDA out of memory")))
        self.assertTrue(is_gpu_error(RuntimeError("cublasLt64_13.dll not found")))
        self.assertTrue(is_gpu_error(RuntimeError("TensorRT device invalid")))
        self.assertFalse(is_gpu_error(FileNotFoundError("no model file")))
        self.assertFalse(is_gpu_error(ValueError("bad mask size")))

    def test_no_downgrade_when_normal(self):
        engine = DummyEngine()
        result, downgraded = run_with_cpu_fallback(engine, engine.call)
        self.assertEqual(result, "ok")
        self.assertFalse(downgraded)
        self.assertEqual(engine.calls, 1)
        self.assertFalse(engine.force_cpu)

    def test_downgrade_to_cpu_once(self):
        engine = DummyEngine(failures=1)
        result, downgraded = run_with_cpu_fallback(engine, engine.call)
        self.assertEqual(result, "ok")
        self.assertTrue(downgraded)
        self.assertTrue(engine.force_cpu)
        self.assertEqual(engine.calls, 2)
        self.assertIn("CPU", CPU_NOTICE)

    def test_non_gpu_error_not_retried(self):
        engine = DummyEngine()

        def missing_model():
            engine.calls += 1
            raise FileNotFoundError("找不到模型")

        with self.assertRaises(RuntimeError) as ctx:
            run_with_cpu_fallback(engine, missing_model)
        self.assertIn("一键启用 AI.bat", str(ctx.exception))
        self.assertEqual(engine.calls, 1)

    def test_downgrade_still_fails_gives_guidance(self):
        engine = DummyEngine(failures=5)
        with self.assertRaises(RuntimeError) as ctx:
            run_with_cpu_fallback(engine, engine.call)
        text = str(ctx.exception)
        self.assertIn("CPU", text)
        self.assertIn("一键启用 AI.bat", text)
        self.assertTrue(engine.force_cpu)
        self.assertEqual(engine.calls, 2)

    def test_friendly_error_for_missing_dll(self):
        text = friendly_ai_error(ImportError("cublasLt64_13.dll 找不到"))
        self.assertIn("一键启用 AI.bat", text)
        self.assertIn("依赖", text)

    def test_friendly_error_for_missing_model(self):
        text = friendly_ai_error(FileNotFoundError("找不到 LaMa 模型"))
        self.assertIn("ai/models/", text)
        self.assertIn("一键启用 AI.bat", text)


if __name__ == "__main__":
    unittest.main()
