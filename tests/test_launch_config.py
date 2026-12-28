"""启动配置测试：启动画面时长与无终端启动入口。"""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from main import SPLASH_PATH, load_splash_duration  # noqa: E402


class LaunchConfigTest(unittest.TestCase):
    def test_splash_duration_is_800ms(self):
        cfg_path = os.path.join(os.path.dirname(SPLASH_PATH), "brand.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertEqual(cfg["splash_duration_ms"], 800)
        self.assertEqual(load_splash_duration(), 800)

    def test_vbs_launcher_is_hidden(self):
        path = os.path.join(ROOT, "run.vbs")
        self.assertTrue(os.path.exists(path))
        with open(path, "r", encoding="ascii") as f:
            text = f.read()
        self.assertIn("pythonw.exe", text)
        self.assertIn("sh.Run cmd, 0, False", text)

    def test_bat_launcher_uses_pythonw(self):
        path = os.path.join(ROOT, "run.bat")
        with open(path, "r", encoding="ascii") as f:
            text = f.read()
        self.assertIn("pythonw.exe", text)
        self.assertIn("start \"\"", text)


if __name__ == "__main__":
    unittest.main()
