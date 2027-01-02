"""版本号、检查更新、日志与帮助菜单的测试。"""

import logging
import os
import sys
import tempfile
import threading
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import app_log  # noqa: E402
from app.update_checker import is_newer, parse_version  # noqa: E402
from app.version import app_version  # noqa: E402
from tools.version_sync import read_version  # noqa: E402


class VersionAndUpdateTest(unittest.TestCase):
    def test_app_version_from_brand_json(self):
        # 不写死版本号：每次发版递增后测试仍应通过，并与根目录 VERSION 一致
        self.assertEqual(app_version(), read_version())

    def test_parse_version_and_newer(self):
        self.assertEqual(parse_version("v0.6"), (0, 6))
        self.assertEqual(parse_version("AuroraMate v1.2.3"), (1, 2, 3))
        self.assertTrue(is_newer("v0.7", "0.6"))
        self.assertTrue(is_newer("v0.6.1", "0.6"))
        self.assertTrue(is_newer("v1.0", "0.10"))  # 1 > 0 第一位
        self.assertFalse(is_newer("v0.6", "0.6"))
        self.assertFalse(is_newer("v0.5", "0.6"))
        self.assertFalse(is_newer("", "0.6"))
        self.assertTrue(is_newer("v0.10", "0.9.9"))


class LoggingTest(unittest.TestCase):
    def test_setup_logging_writes_crash_traceback(self):
        old_env = os.environ.get("AURORAMATE_LOG_DIR")
        old_excepthook = sys.excepthook
        old_thread_hook = getattr(threading, "excepthook", None)
        root = logging.getLogger()
        old_handlers = list(root.handlers)
        old_level = root.level
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["AURORAMATE_LOG_DIR"] = tmp
            try:
                path = app_log.setup_logging()
                self.assertTrue(path.startswith(tmp))
                try:
                    raise ValueError("测试崩溃信息")
                except ValueError:
                    sys.excepthook(*sys.exc_info())
                for handler in list(root.handlers):
                    handler.flush()
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                self.assertIn("测试崩溃信息", text)
                self.assertIn("未捕获异常", text)
            finally:
                for handler in list(root.handlers):
                    if handler not in old_handlers:
                        root.removeHandler(handler)
                        handler.close()
                root.setLevel(old_level)
                sys.excepthook = old_excepthook
                if old_thread_hook is not None:
                    threading.excepthook = old_thread_hook
                if old_env is None:
                    os.environ.pop("AURORAMATE_LOG_DIR", None)
                else:
                    os.environ["AURORAMATE_LOG_DIR"] = old_env


class HelpMenuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from app.main_window import MainWindow
        self.window = MainWindow()
        self._msgs = []
        self._orig_info = QMessageBox.information
        self._orig_warn = QMessageBox.warning
        self._orig_about = QMessageBox.about
        QMessageBox.information = lambda *a, **k: self._msgs.append(("info", a[1:]))
        QMessageBox.warning = lambda *a, **k: self._msgs.append(("warn", a[1:]))
        QMessageBox.about = lambda *a, **k: self._msgs.append(("about", a[1:]))

    def tearDown(self):
        QMessageBox.information = self._orig_info
        QMessageBox.warning = self._orig_warn
        QMessageBox.about = self._orig_about
        self.window.close()

    def test_help_menu_has_new_actions(self):
        texts = []
        for menu_action in self.window.menuBar().actions():
            menu = menu_action.menu()
            if menu is not None and menu_action.text() == "帮助":
                texts = [a.text() for a in menu.actions()]
        for label in ("快捷键一览", "检查更新", "打开日志文件夹", "关于 AuroraMate"):
            self.assertIn(label, texts)

    def test_about_uses_real_version(self):
        self.window._show_about()
        self.assertEqual(self._msgs[-1][0], "about")
        self.assertIn(f"v{read_version()}", self._msgs[-1][1][1])

    def test_update_checked_newer_and_latest(self):
        self.window._on_update_checked("v0.5", "", "")
        self.assertEqual(self._msgs[-1][0], "info")
        self.assertIn("已是最新版本", self._msgs[-1][1][1])

        self.window._on_update_checked("", "", "网络不可用")
        self.assertEqual(self._msgs[-1][0], "warn")
        self.assertIn("网络不可用", self._msgs[-1][1][1])

    def test_update_checked_newer_opens_dialog(self):
        orig_q = QMessageBox.question
        QMessageBox.question = lambda *a, **k: QMessageBox.No
        try:
            self.window._on_update_checked("v9.9", "https://example.com", "")
        finally:
            QMessageBox.question = orig_q
        self.assertIn("发现新版本", self.window.statusBar().currentMessage())


if __name__ == "__main__":
    unittest.main()
