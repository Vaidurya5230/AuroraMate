"""打包版「一键安装 AI 功能」的纯逻辑与界面流程测试（不触发真实下载）。"""

import os
import sys
import subprocess
import tempfile
import unittest
import warnings
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai import env_paths  # noqa: E402
from app import ai_installer  # noqa: E402
from tools import setup_ai  # noqa: E402

SHA_A = "a" * 64
SHA_B = "b" * 64


class FakeSignal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in self.slots:
            slot(*args)


class FakeWorker:
    def __init__(self, parent=None):
        self.progressChanged = FakeSignal()
        self.finishedWithResult = FakeSignal()
        self.cancelled = FakeSignal()
        self.started = False
        self.deleted = False
        self.cancel_called = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancel_called = True

    def deleteLater(self):
        self.deleted = True


class PureLogicTests(unittest.TestCase):
    def test_model_manifest_matches_setup_script(self):
        self.assertEqual(ai_installer.MODELS, setup_ai.MODELS)

    def test_pick_wheel_highest_matching_python(self):
        html = (
            '<a href="../../packages/aa/onnxruntime-1.20.0-cp313-cp313-win_amd64.whl'
            f'#sha256={SHA_A}">onnxruntime-1.20.0-cp313-cp313-win_amd64.whl</a>\n'
            '<a href="../../packages/bb/onnxruntime-1.32.0-cp313-cp313-win_amd64.whl'
            f'#sha256={SHA_B}">onnxruntime-1.32.0-cp313-cp313-win_amd64.whl</a>\n'
            '<a href="../../packages/cc/onnxruntime-1.33.0-cp312-cp312-win_amd64.whl'
            f'#sha256={SHA_A}">onnxruntime-1.33.0-cp312-cp312-win_amd64.whl</a>\n'
            '<a href="../../packages/dd/onnxruntime-1.40.0-cp313-cp313-win_amd64.whl'
            '">no hash</a>\n'
        )
        index = "https://pypi.tuna.tsinghua.edu.cn/simple/onnxruntime/"
        wheel = ai_installer.pick_onnxruntime_wheel(html, index, "cp313")
        self.assertIsNotNone(wheel)
        self.assertEqual(wheel["version"], "1.32.0")
        self.assertEqual(wheel["sha256"], SHA_B)
        self.assertEqual(
            wheel["url"],
            "https://pypi.tuna.tsinghua.edu.cn/packages/bb/"
            "onnxruntime-1.32.0-cp313-cp313-win_amd64.whl",
        )
        self.assertIsNone(ai_installer.pick_onnxruntime_wheel(html, index, "cp311"))

    def test_extract_zip_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, "good.zip")
            with zipfile.ZipFile(good, "w") as zf:
                zf.writestr("onnxruntime/__init__.py", "ok")
            dest = os.path.join(tmp, "out")
            ai_installer.extract_zip_safe(good, dest)
            self.assertTrue(os.path.isfile(os.path.join(dest, "onnxruntime", "__init__.py")))

            bad = os.path.join(tmp, "bad.zip")
            with zipfile.ZipFile(bad, "w") as zf:
                zf.writestr("../evil.txt", "x")
            with self.assertRaises(ValueError):
                ai_installer.extract_zip_safe(bad, os.path.join(tmp, "out2"))

    def test_env_override_and_model_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("AURORAMATE_AI_DIR")
            os.environ["AURORAMATE_AI_DIR"] = tmp
            try:
                self.assertEqual(env_paths.models_dir(), os.path.join(tmp, "models"))
                self.assertEqual(env_paths.runtime_dir(), os.path.join(tmp, "runtime"))
                self.assertEqual(env_paths.ai_data_dir(), tmp)
            finally:
                if old is None:
                    os.environ.pop("AURORAMATE_AI_DIR", None)
                else:
                    os.environ["AURORAMATE_AI_DIR"] = old
        self.assertTrue(env_paths.models_dir().endswith(os.path.join("ai", "models")))

    def test_engine_default_model_path_follows_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, AURORAMATE_AI_DIR=tmp, QT_QPA_PLATFORM="offscreen")
            code = (
                "import ai.upscale_engine as u, ai.inpaint_engine as i, ai.denoise_engine as d;"
                "print(u.DEFAULT_MODEL_PATH);print(i.DEFAULT_MODEL_PATH);print(d.DEFAULT_MODEL_PATH)"
            )
            out = subprocess.run(
                [sys.executable, "-c", code], cwd=ROOT, env=env,
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            lines = out.stdout.strip().splitlines()
            self.assertEqual(len(lines), 3)
            for line in lines:
                self.assertTrue(line.startswith(tmp), line)
            self.assertTrue(lines[0].endswith("realesrgan_x4plus.onnx"))
            self.assertTrue(lines[1].endswith("lama_fp32.onnx"))
            self.assertTrue(lines[2].endswith("scunet_color_real_psnr.onnx"))


class FrozenInstallFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from app.main_window import MainWindow
        self.window = MainWindow()
        self._msgs = []
        self._orig_info = QMessageBox.information
        self._orig_warn = QMessageBox.warning
        self._orig_worker = ai_installer.AIInstallWorker
        import app.ai_panel as ai_panel
        self._panel = ai_panel
        QMessageBox.information = lambda *a, **k: self._msgs.append(("info", a[1:]))
        QMessageBox.warning = lambda *a, **k: self._msgs.append(("warn", a[1:]))
        self._had_frozen = hasattr(sys, "frozen")
        self._old_frozen = getattr(sys, "frozen", None)
        sys.frozen = True

    def tearDown(self):
        QMessageBox.information = self._orig_info
        QMessageBox.warning = self._orig_warn
        self._panel.AIInstallWorker = self._orig_worker
        if self._had_frozen:
            sys.frozen = self._old_frozen
        else:
            del sys.frozen
        self.window.close()

    def test_frozen_click_starts_in_app_worker_and_finishes(self):
        created = []

        def factory(parent=None):
            w = FakeWorker(parent)
            created.append(w)
            return w

        self._panel.AIInstallWorker = factory
        self.window._ai_install_worker = None
        self.window._on_ai_install()
        self.assertEqual(len(created), 1)
        worker = created[0]
        self.assertTrue(worker.started)
        self.assertIs(self.window._ai_install_worker, worker)
        self.assertFalse(self.window._ai_install_button.isEnabled())
        self.assertIn("正在安装", self.window._ai_install_button.text())

        # 进度回调刷新状态文字和进度条
        self.assertFalse(self.window._ai_progress.isHidden())
        self.assertFalse(self.window._ai_cancel_button.isHidden())
        worker.progressChanged.emit(42, "下载 lama_fp32.onnx：100 / 199 MB")
        self.assertEqual(self.window._ai_progress.value(), 42)
        self.assertIn("42%", self.window._ai_env_status.text())
        self.assertIn("lama_fp32.onnx", self.window._ai_env_status.text())

        # 安装完成（测试环境无模型 → 走"仍缺功能"警告分支）
        worker.finishedWithResult.emit(True, "AI 功能已全部就绪，可以直接使用。")
        self.assertIsNone(self.window._ai_install_worker)
        self.assertTrue(worker.deleted)
        self.assertTrue(self.window._ai_install_button.isEnabled())
        self.assertEqual(self.window._ai_install_button.text(), "一键安装 AI 功能")
        self.assertTrue(self.window._ai_progress.isHidden())
        self.assertTrue(self.window._ai_cancel_button.isHidden())
        self.assertTrue(self._msgs)

    def test_cancel_button_requests_cancel_and_resets_ui(self):
        from app import ai_installer
        created = []
        self._panel.AIInstallWorker = lambda parent=None: (
            created.append(FakeWorker(parent)) or created[-1]
        )
        self.window._on_ai_install()
        worker = created[0]
        self.window._on_ai_cancel_clicked()
        self.assertTrue(worker.cancel_called)
        self.assertFalse(self.window._ai_cancel_button.isEnabled())
        self.assertIn("正在取消", self.window._ai_cancel_button.text())

        worker.cancelled.emit()
        self.assertIsNone(self.window._ai_install_worker)
        self.assertTrue(worker.deleted)
        self.assertTrue(self.window._ai_install_button.isEnabled())
        self.assertTrue(self.window._ai_progress.isHidden())
        self.assertTrue(self.window._ai_cancel_button.isHidden())
        self.assertIn("已取消", self.window.statusBar().currentMessage())

    def test_frozen_double_click_ignored(self):
        worker = FakeWorker()
        self.window._ai_install_worker = worker
        self._panel.AIInstallWorker = lambda parent=None: None
        self.window._on_ai_install()
        self.assertIs(self.window._ai_install_worker, worker)


if __name__ == "__main__":
    unittest.main()
