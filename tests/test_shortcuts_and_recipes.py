"""快捷键、复制粘贴调整参数、配方导入导出与 1:1 缩放的测试（离屏）。"""

import json
import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from engine.presets import load_preset  # noqa: E402


class ShortcutRecipeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = os.path.join(self.tmp.name, "s.ini")
        self.img_path = os.path.join(self.tmp.name, "photo.png")
        Image.new("RGB", (64, 48), (120, 140, 160)).save(self.img_path)
        from app.main_window import MainWindow
        self.window = MainWindow()
        self.window._user_presets_dir = os.path.join(self.tmp.name, "Presets")
        self._msgs = []
        self._orig_warn = QMessageBox.warning
        self._orig_info = QMessageBox.information
        QMessageBox.warning = lambda *a, **k: self._msgs.append(("warn", a[1:]))
        QMessageBox.information = lambda *a, **k: self._msgs.append(("info", a[1:]))

    def tearDown(self):
        QMessageBox.warning = self._orig_warn
        QMessageBox.information = self._orig_info
        self.window._dirty = False
        self.window.close()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def test_zoom_actual_reaches_pixel_size(self):
        canvas = PhotoCanvas()
        canvas.resize(400, 300)
        big = Image.new("RGB", (1200, 900), (50, 60, 70))
        canvas.set_image(big)
        self.assertEqual(canvas.zoom(), 1.0)
        canvas.zoom_actual()
        self.assertGreater(canvas.zoom(), 1.0)
        self.assertAlmostEqual(canvas._display_rect[2], 1200, delta=2)
        canvas.reset_zoom()
        self.assertEqual(canvas.zoom(), 1.0)

    def test_space_hold_shows_original(self):
        self.window._load_image_path(self.img_path)
        self.assertFalse(self.window._comparing)
        press = QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier)
        self.window.keyPressEvent(press)
        self.assertTrue(self.window._comparing)
        release = QKeyEvent(QEvent.KeyRelease, Qt.Key_Space, Qt.NoModifier)
        self.window.keyReleaseEvent(release)
        self.assertFalse(self.window._comparing)

    def test_copy_and_paste_adjustments(self):
        self.window._load_image_path(self.img_path)
        self.window._sliders["brightness"].setValue(60)
        self.window._copy_adjustments()
        text = QApplication.clipboard().text()
        self.assertIn('"adjust"', text)
        self.assertEqual(json.loads(text)["adjust"][0], 60)

        # 改回 0 再粘贴：应恢复到 60，并入历史可撤销
        self.window._sliders["brightness"].setValue(0)
        self.window._paste_adjustments()
        self.assertEqual(self.window._sliders["brightness"].value(), 60)
        self.assertEqual(self.window._history[-1].label, "粘贴调整参数")
        self.assertTrue(self.window._dirty)

    def test_paste_invalid_clipboard_warns(self):
        self.window._load_image_path(self.img_path)
        QApplication.clipboard().setText("not json at all")
        self.window._paste_adjustments()
        self.assertTrue(self._msgs)
        self.assertEqual(self._msgs[-1][0], "warn")

    def test_export_and_import_preset_json(self):
        self.window._load_image_path(self.img_path)
        self.window._sliders["brightness"].setValue(45)
        export_path = os.path.join(self.tmp.name, "shared.json")
        orig_save = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = lambda *a, **k: (export_path, "")
        try:
            self.window._export_preset()
        finally:
            QFileDialog.getSaveFileName = orig_save
        self.assertTrue(os.path.isfile(export_path))
        preset = load_preset(export_path)
        self.assertEqual(preset["adjust"][0], 45)

        orig_open = QFileDialog.getOpenFileName
        QFileDialog.getOpenFileName = lambda *a, **k: (export_path, "")
        try:
            self.window._import_preset()
        finally:
            QFileDialog.getOpenFileName = orig_open
        names = [self.window._preset_choice.itemData(i)
                 for i in range(self.window._preset_choice.count())]
        self.assertIn(preset["name"], names)

    def test_shortcut_actions_registered(self):
        shortcuts = {}
        for menu_action in self.window.menuBar().actions():
            menu = menu_action.menu()
            if menu is None:
                continue
            for action in menu.actions():
                if action.shortcut().toString():
                    shortcuts[action.text()] = action.shortcut().toString()
        self.assertEqual(shortcuts.get("复制调整参数"), "Ctrl+Shift+C")
        self.assertEqual(shortcuts.get("粘贴调整参数"), "Ctrl+Shift+V")
        self.assertEqual(shortcuts.get("实际大小 1:1"), "1")
        self.assertEqual(shortcuts.get("适应窗口"), "0")
        self.assertEqual(shortcuts.get("快捷键一览"), "F1")


if __name__ == "__main__":
    unittest.main()
