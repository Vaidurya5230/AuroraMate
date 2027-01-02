"""界面偏好记忆、最近文件、拖拽打开与未保存退出提醒的测试（离屏）。"""

import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

from PIL import Image  # noqa: E402
from PySide6.QtCore import QMimeData, QUrl  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import settings as app_settings  # noqa: E402


class _FakeDropEvent:
    def __init__(self, mime):
        self._mime = mime

    def mimeData(self):
        return self._mime

    def acceptProposedAction(self):
        pass

    def ignore(self):
        pass


class UiSettingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "settings.ini")
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = self.ini
        self.img_path = os.path.join(self.tmp.name, "photo.png")
        Image.new("RGB", (40, 30), (120, 140, 160)).save(self.img_path)
        self.window = None
        self._orig_info = QMessageBox.information
        self._msgs = []
        QMessageBox.information = lambda *a, **k: self._msgs.append(("info", a[1:]))

    def tearDown(self):
        QMessageBox.information = self._orig_info
        if self.window is not None:
            # 跳过退出询问，确保测试收尾不弹窗
            self.window._dirty = False
            self.window.close()
            self.window.deleteLater()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def _new_window(self):
        from app.main_window import MainWindow
        self.window = MainWindow()
        return self.window

    def test_window_settings_roundtrip(self):
        w1 = self._new_window()
        w1.resize(1280, 800)
        w1.show()
        QApplication.processEvents()
        w1._tabs.setCurrentIndex(3)
        total = sum(w1._main_splitter.sizes())
        left_target, right_target = 230, 380
        w1._main_splitter.setSizes([left_target, total - left_target - right_target, right_target])
        saved_left, saved_right = w1._main_splitter.sizes()[0], w1._main_splitter.sizes()[2]
        self.assertEqual(saved_left, left_target)
        self.assertEqual(saved_right, right_target)
        w1._save_window_settings()
        w1._dirty = False
        w1.close()
        self.window = None
        # 清掉几何记录，避免离屏测试的小屏幕把窗口缩到放不下三栏
        store = app_settings.get_settings()
        store.remove("window/geometry")
        store.sync()

        w2 = self._new_window()
        w2.resize(1280, 800)
        w2.show()
        QApplication.processEvents()
        self.assertEqual(w2._tabs.currentIndex(), 3)
        self.assertEqual(w2._main_splitter.sizes()[0], saved_left)
        self.assertEqual(w2._main_splitter.sizes()[2], saved_right)

    def test_default_right_width_fits_cards_without_horizontal_scroll(self):
        from PySide6.QtWidgets import QScrollArea
        w = self._new_window()
        w.resize(1280, 800)
        w.show()
        QApplication.processEvents()
        right_width = w._right_widget.width()
        self.assertEqual(right_width, w._default_right_width())
        self.assertGreaterEqual(right_width, 280)
        self.assertLessEqual(right_width, 560)
        # 每个分页的卡片都在右栏内，调整页不出现横向滚动条
        for i in range(w._tabs.count()):
            w._tabs.setCurrentIndex(i)
            QApplication.processEvents()
            page = w._tabs.widget(i)
            if isinstance(page, QScrollArea):
                self.assertFalse(page.horizontalScrollBar().isVisible(), "不应出现横向滚动条")
                self.assertLessEqual(page.widget().width(), page.viewport().width())

    def test_old_settings_without_layout_version_use_new_defaults(self):
        store = app_settings.get_settings()
        store.setValue("ui/right_width", 320)
        store.remove("ui/layout_version")
        store.remove("ui/left_width")
        store.sync()
        w = self._new_window()
        w.resize(1280, 800)
        w.show()
        QApplication.processEvents()
        self.assertEqual(w._right_widget.width(), w._default_right_width())
        self.assertEqual(w._left_widget.width(), 220)

    def test_load_image_records_recent_and_last_dir(self):
        w = self._new_window()
        self.assertTrue(w._load_image_path(self.img_path))
        self.assertFalse(w._dirty)
        self.assertEqual(w.windowTitle(), "AuroraMate - photo.png")
        self.assertIn(os.path.abspath(self.img_path), app_settings.load_recent_files())
        self.assertEqual(app_settings.get_last_dir(), os.path.abspath(self.tmp.name))

        actions = [a.text() for a in w._recent_menu.actions()]
        self.assertIn(os.path.abspath(self.img_path), actions)
        self.assertIn("清除最近记录", actions)

    def test_open_recent_removes_missing_file(self):
        w = self._new_window()
        missing = os.path.join(self.tmp.name, "gone.jpg")
        app_settings.add_recent_file(missing)
        w._refresh_recent_menu()
        w._open_recent(missing)
        self.assertTrue(self._msgs)
        self.assertIn("不存在", self._msgs[-1][1][1])
        self.assertNotIn(missing, app_settings.load_recent_files())

    def test_drag_drop_picks_supported_image(self):
        from app.main_window import MainWindow
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(self.img_path)])
        event = _FakeDropEvent(mime)
        self.assertEqual(
            os.path.normpath(MainWindow._dropped_image_path(event)),
            os.path.normpath(self.img_path),
        )
        bad_mime = QMimeData()
        bad_mime.setUrls([QUrl.fromLocalFile(os.path.join(self.tmp.name, "a.txt"))])
        self.assertIsNone(MainWindow._dropped_image_path(_FakeDropEvent(bad_mime)))

        w = self._new_window()
        w.dropEvent(_FakeDropEvent(mime))
        self.assertIsNotNone(w._original_full)
        self.assertEqual(w.windowTitle(), "AuroraMate - photo.png")

    def test_dirty_close_prompt_cancel_then_discard(self):
        w = self._new_window()
        w.show()
        QApplication.processEvents()
        w._load_image_path(self.img_path)
        w._on_slider_pressed()
        w._sliders["brightness"].setValue(40)
        w._on_slider_released()
        self.assertTrue(w._dirty)

        w._confirm_close = lambda: "cancel"
        w.close()
        self.assertTrue(w.isVisible())

        w._confirm_close = lambda: "discard"
        w.close()
        self.assertFalse(w.isVisible())
        self.window = None

    def test_hidden_window_with_dirty_flag_does_not_prompt(self):
        w = self._new_window()
        w._dirty = True

        def _boom():
            raise AssertionError("隐藏窗口（测试/未显示）不应弹退出询问")

        w._confirm_close = _boom
        w.close()  # 不应抛异常
        self.window = None

    def test_recent_files_dedupe_and_limit(self):
        app_settings.clear_recent_files()
        paths = [os.path.join(self.tmp.name, f"p{i}.jpg") for i in range(12)]
        for path in paths:
            app_settings.add_recent_file(path)
        app_settings.add_recent_file(paths[5])  # 重复打开应移到最前
        recent = app_settings.load_recent_files()
        self.assertEqual(len(recent), app_settings.MAX_RECENT_FILES)
        self.assertEqual(recent[0], os.path.abspath(paths[5]))
        self.assertEqual(len(set(recent)), len(recent))

    def test_open_image_ignores_checked_bool_from_triggered_signal(self):
        """菜单「文件 → 打开」的 triggered 会传 checked=False，不能被当成目录。"""
        from unittest.mock import patch
        from app.main_window import OPEN_FILE_FILTER
        w = self._new_window()
        with patch(
            "app.main_window.QFileDialog.getOpenFileName",
            return_value=(self.img_path, OPEN_FILE_FILTER),
        ) as dialog:
            # 复现 QAction.triggered.emit(False) 的调用方式
            w._open_image(False)
        args = dialog.call_args[0]
        self.assertEqual(args[0], w)
        self.assertIsInstance(args[2], str, "目录参数必须是字符串，不能是 bool")
        self.assertEqual(args[3], OPEN_FILE_FILTER)
        self.assertIsNotNone(w._original_full, "选中的图片应被载入")
        self.assertEqual(w._original_full.size, (40, 30))


if __name__ == "__main__":
    unittest.main()
