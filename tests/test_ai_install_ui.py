"""「AI 功能」页一键安装按钮的离屏界面测试（不触发真实安装）。"""

import os
import sys
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.main_window import MainWindow  # noqa: E402


class _FakeProc:
    def __init__(self, returncode=None):
        self.returncode = returncode

    def poll(self):
        return self.returncode


class AIInstallUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self._msgs = []
        self._orig_info = QMessageBox.information
        self._orig_warn = QMessageBox.warning
        QMessageBox.information = lambda *a, **k: self._msgs.append(("info", a[1:]))
        QMessageBox.warning = lambda *a, **k: self._msgs.append(("warn", a[1:]))

    def tearDown(self):
        QMessageBox.information = self._orig_info
        QMessageBox.warning = self._orig_warn
        self.window.close()

    def test_button_and_env_status_exist(self):
        ai_page = self.window._tabs.widget(
            [self.window._tabs.tabText(i) for i in range(self.window._tabs.count())]
            .index("AI 功能")
        )
        buttons = [b.text() for b in ai_page.findChildren(QPushButton)]
        self.assertIn("一键安装 AI 功能", buttons)
        text = self.window._ai_env_status.text()
        self.assertTrue("就绪" in text or "尚未安装" in text)

    def test_install_disabled_when_script_missing(self):
        self.window._ai_install_proc = None
        orig = os.path.isfile
        try:
            os.path.isfile = lambda p: False if str(p).endswith("setup_ai.py") else orig(p)
            self.window._on_ai_install()
        finally:
            os.path.isfile = orig
        self.assertIsNone(self.window._ai_install_proc)
        self.assertEqual(self._msgs[0][0], "info")
        self.assertIn("找不到安装脚本", self._msgs[0][1][1])

    def test_install_flow_and_poll(self):
        import app.ai_panel as ai_panel
        proc = _FakeProc(returncode=None)
        calls = []
        orig_popen = ai_panel.subprocess.Popen
        ai_panel.subprocess.Popen = lambda *a, **k: (calls.append((a, k)), proc)[1]
        try:
            self.window._on_ai_install()
        finally:
            ai_panel.subprocess.Popen = orig_popen
        self.assertIs(self.window._ai_install_proc, proc)
        self.assertFalse(self.window._ai_install_button.isEnabled())
        self.assertIn("正在安装", self.window._ai_env_status.text())

        # 进程仍在运行：状态不变
        self.window._poll_ai_install()
        self.assertIsNotNone(self.window._ai_install_proc)

        # 进程结束：恢复按钮并重新检测
        proc.returncode = 0
        checks = []
        self.window._refresh_ai_availability = lambda: checks.append(1)
        self.window._poll_ai_install()
        self.assertIsNone(self.window._ai_install_proc)
        self.assertEqual(checks, [1])
        self.assertTrue(self.window._ai_install_button.isEnabled())
        self.assertEqual(self.window._ai_install_button.text(), "一键安装 AI 功能")
        self.assertTrue(self._msgs)


if __name__ == "__main__":
    unittest.main()
