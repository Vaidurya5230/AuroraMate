"""仿制图章（Clone Stamp）引擎、镜头映射与界面交互测试（离屏运行）。"""

import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.canvas import PhotoCanvas  # noqa: E402
from app.main_window import MainWindow  # noqa: E402
from engine.clone_stamp import paint_clone_stroke  # noqa: E402
from engine.lens import (  # noqa: E402
    apply_lens_correction,
    lens_output_gain_norm,
    lens_output_to_source_norm,
)
from engine.lens_db import find_builtin_profile  # noqa: E402


def make_pattern(width=400, height=300):
    """横向/纵向渐变的测试图，不同位置颜色可区分。"""
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.stack([
        xx * 255.0 / max(1, width - 1),
        yy * 255.0 / max(1, height - 1),
        np.full_like(xx, 90.0),
    ], axis=2).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def pixmap_to_array(pixmap):
    """QPixmap → (高, 宽, 3) uint8 RGB 数组，便于逐像素对比。"""
    qimg = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
    w, h = qimg.width(), qimg.height()
    row = qimg.bytesPerLine()
    raw = np.frombuffer(bytes(qimg.constBits()), dtype=np.uint8).reshape(h, row)
    return raw[:, :w * 3].reshape(h, w, 3).copy()


class CloneEngineTest(unittest.TestCase):
    def _patch_image(self):
        arr = np.full((140, 180, 3), 30, dtype=np.uint8)
        arr[20:60, 20:70] = (220, 120, 60)  # 源区域
        return Image.fromarray(arr, "RGB")

    def test_clone_copies_at_offset_without_touching_input(self):
        img = self._patch_image()
        before = np.asarray(img).copy()
        out = paint_clone_stroke(
            img, [(120, 80)], radius=10, offset=(-80, -30),
            hardness=100, opacity=100,
        )
        a = np.asarray(out)
        self.assertEqual(tuple(int(v) for v in a[80, 120]), (220, 120, 60))
        self.assertTrue(np.array_equal(np.asarray(img), before), "输入图像不应被修改")
        # 笔刷范围外保持原样（原始色块在 x 20~70、y 20~60）
        self.assertEqual(tuple(int(v) for v in a[110, 30]), (30, 30, 30))
        # 独立副本
        self.assertIsNot(out, img)

    def test_soft_edge_and_opacity(self):
        img = self._patch_image()
        # 半径 20，目标在 (120,80)，源对应 (40,40) 全在色块里
        hard = np.asarray(paint_clone_stroke(
            img, [(120, 80)], radius=20, offset=(-80, -40), hardness=100, opacity=100
        ))
        soft = np.asarray(paint_clone_stroke(
            img, [(120, 80)], radius=20, offset=(-80, -40), hardness=0, opacity=100
        ))
        # 距圆心 15px 处：硬边仍是源色，软边是过渡值
        self.assertEqual(tuple(hard[80, 135]), (220, 120, 60))
        edge = tuple(int(v) for v in soft[80, 135])
        self.assertGreater(edge[0], 30)
        self.assertLess(edge[0], 220)
        # 中心在硬边笔刷下等于源色；50% 不透明度为中间值
        half = np.asarray(paint_clone_stroke(
            img, [(120, 80)], radius=20, offset=(-80, -40), hardness=100, opacity=50
        ))
        self.assertEqual(tuple(int(v) for v in half[80, 120]), (125, 75, 45))
        self.assertEqual(tuple(int(v) for v in hard[80, 120]), (220, 120, 60))

    def test_gain_multiplies_sampled_pixels(self):
        img = self._patch_image()
        out = np.asarray(paint_clone_stroke(
            img, [(120, 80)], radius=6, offset=(-80, -30),
            hardness=100, opacity=100, gain=1.2,
        ))
        # 220 * 1.2 = 264 截断到 255，120 * 1.2 = 144，60 * 1.2 = 72
        self.assertEqual(tuple(int(v) for v in out[80, 120]), (255, 144, 72))

    def test_source_out_of_bounds_is_skipped(self):
        img = self._patch_image()
        out = np.asarray(paint_clone_stroke(
            img, [(5, 5)], radius=6, offset=(500, 500), hardness=100, opacity=100
        ))
        self.assertTrue(np.array_equal(out, np.asarray(img)))
        self.assertTrue(np.array_equal(
            np.asarray(paint_clone_stroke(img, [], 6, (0, 0))), np.asarray(img)
        ))

    def test_fast_drag_is_continuous(self):
        arr = np.full((200, 300, 3), 30, dtype=np.uint8)
        arr[70:110, 20:160] = (200, 200, 200)  # 源条带
        img = Image.fromarray(arr, "RGB")
        # 目标 y=50，x 从 150 拖到 280；偏移 (-130, 40) 使其取样源条带
        out = np.asarray(paint_clone_stroke(
            img, [(150, 50), (280, 50)], radius=8, offset=(-130, 40),
            hardness=100, opacity=100,
        ))
        for x in range(155, 276, 20):
            self.assertGreater(int(out[50, x, 0]), 180, f"x={x} 处断笔")
        self.assertEqual(int(out[50, 100, 0]), 30)

    def test_stroke_does_not_double_blend_inside_one_stroke(self):
        arr = np.zeros((140, 160, 3), dtype=np.uint8)
        arr[90:130, 10:150] = (200, 200, 200)  # 源条带（y 90~130）
        img = Image.fromarray(arr, "RGB")
        # 同一笔来回涂抹同一位置，50% 不透明度仍只混合一次
        out = np.asarray(paint_clone_stroke(
            img, [(60, 60), (62, 60), (60, 60)], radius=12, offset=(0, 50),
            hardness=100, opacity=50,
        ))
        # 目标 y=60 取样源 y=110（200），50% 叠加到原 0 上应只得到 100
        self.assertEqual(int(out[60, 60, 0]), 100)
        # 源条带本身不变
        self.assertEqual(int(out[110, 60, 0]), 200)


class LensMappingTest(unittest.TestCase):
    def test_lens_mapping_matches_full_correction(self):
        profile = find_builtin_profile("Canon RF 24-50mm F4.5-6.3 IS STM", 28.0, 6.3)
        self.assertIsNotNone(profile)
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (240, 360, 3), dtype=np.uint8)
        img = Image.fromarray(base, "RGB")
        corrected = np.asarray(apply_lens_correction(img, profile))
        W, H = img.size
        for x, y in [(30, 20), (180, 120), (330, 220), (340, 30), (60, 200)]:
            u, v = (x + 0.5) / W, (y + 0.5) / H
            su, sv = lens_output_to_source_norm(profile, W, H, u, v)
            sx, sy = su * W - 0.5, sv * H - 0.5
            x0, y0 = int(np.floor(sx)), int(np.floor(sy))
            x1, y1 = min(W - 1, x0 + 1), min(H - 1, y0 + 1)
            fx, fy = sx - x0, sy - y0
            sample = (base[y0, x0] * (1 - fx) + base[y0, x1] * fx) * (1 - fy) + \
                     (base[y1, x0] * (1 - fx) + base[y1, x1] * fx) * fy
            gain = lens_output_gain_norm(profile, W, H, u, v)
            expected = np.clip(sample * gain, 0, 255)
            self.assertLess(float(np.abs(expected - corrected[y, x]).max()), 1.5)

    def test_identity_and_corner_gain(self):
        W, H = 200, 150
        self.assertEqual(lens_output_to_source_norm(None, W, H, 0.3, 0.4), (0.3, 0.4))
        self.assertEqual(lens_output_gain_norm(None, W, H, 0.3, 0.4), 1.0)
        profile = find_builtin_profile("Canon RF 24-50mm F4.5-6.3 IS STM", 28.0, 6.3)
        center = lens_output_gain_norm(profile, W, H, 0.5, 0.5)
        corner = lens_output_gain_norm(profile, W, H, 0.02, 0.02)
        self.assertAlmostEqual(center, 1.0, places=3)
        self.assertGreater(corner, 1.0)

    def test_profile_without_distortion_keeps_coordinates(self):
        profile = {"name": "only-vignette", "k1": 0.0, "k2": 0.0, "k3": 0.0,
                   "v1": -0.5, "v2": 0.0, "v3": 0.0,
                   "distortion_strength": 100, "vignette_strength": 100}
        self.assertEqual(lens_output_to_source_norm(profile, 100, 80, 0.3, 0.6), (0.3, 0.6))
        self.assertGreater(lens_output_gain_norm(profile, 100, 80, 0.05, 0.05), 1.0)


class CloneStampUiBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AURORAMATE_SETTINGS_FILE")
        os.environ["AURORAMATE_SETTINGS_FILE"] = os.path.join(self.tmp.name, "s.ini")
        self.image = make_pattern()
        self.path = os.path.join(self.tmp.name, "photo.png")
        self.image.save(self.path)
        self.w = MainWindow()
        self.w.resize(1100, 720)
        self.w.show()
        self.app.processEvents()
        self.assertTrue(self.w._load_image_path(self.path))
        self.app.processEvents()
        self.w._tabs.setCurrentIndex(self.w._clone_tab_index)
        self.app.processEvents()
        self.c = self.w._canvas
        self.i_size = self.c._image_size

    def tearDown(self):
        self.w._dirty = False
        self.w.close()
        self.app.processEvents()
        if self._old_env is None:
            os.environ.pop("AURORAMATE_SETTINGS_FILE", None)
        else:
            os.environ["AURORAMATE_SETTINGS_FILE"] = self._old_env
        self.tmp.cleanup()

    def widget_pos(self, u, v):
        dx, dy, dw, dh = self.c._display_rect
        return QPointF(dx + u * dw, dy + v * dh)

    def send(self, kind, u, v, mods=Qt.NoModifier, button=Qt.LeftButton,
             buttons=Qt.LeftButton):
        event = QMouseEvent(kind, self.widget_pos(u, v), button, buttons, mods)
        if kind == QEvent.MouseButtonPress:
            self.c.mousePressEvent(event)
        elif kind == QEvent.MouseMove:
            self.c.mouseMoveEvent(event)
        else:
            self.c.mouseReleaseEvent(event)

    def px_norm(self, x, y):
        """图片像素坐标（连续）→ 显示图归一化坐标。"""
        w, h = self.i_size
        return ((x + 0.5) / w, (y + 0.5) / h)

    def alt_click(self, u, v):
        self.send(QEvent.MouseButtonPress, u, v, mods=Qt.AltModifier)
        self.send(QEvent.MouseButtonRelease, u, v, mods=Qt.AltModifier)
        self.app.processEvents()

    def drag(self, points, mods=Qt.NoModifier):
        self.send(QEvent.MouseButtonPress, *points[0], mods=mods)
        for u, v in points[1:]:
            self.send(QEvent.MouseMove, u, v, mods=mods,
                      button=Qt.NoButton, buttons=Qt.LeftButton)
        self.send(QEvent.MouseButtonRelease, *points[-1], mods=mods)
        self.app.processEvents()

    def set_params(self, size=20, hardness=100, opacity=100):
        self.w._clone_sliders["size"].setValue(size)
        self.w._clone_sliders["hardness"].setValue(hardness)
        self.w._clone_sliders["opacity"].setValue(opacity)


class CloneStampUiTest(CloneStampUiBase):
    def test_tab_enters_clone_tool_and_leaves_to_mouse(self):
        self.assertEqual(self.c.tool(), PhotoCanvas.TOOL_CLONE)
        self.assertTrue(self.w._clone_tool_button.isChecked())
        # 点按钮取消勾选 → 回到鼠标模式（左键拖动平移）
        self.w._clone_tool_button.click()
        self.app.processEvents()
        self.assertEqual(self.c.tool(), PhotoCanvas.TOOL_ZOOM)
        # 离开「修饰」页再回来会重新进入仿制工具
        self.w._tabs.setCurrentIndex(0)
        self.app.processEvents()
        self.assertEqual(self.c.tool(), PhotoCanvas.TOOL_ZOOM)
        self.w._tabs.setCurrentIndex(self.w._clone_tab_index)
        self.app.processEvents()
        self.assertEqual(self.c.tool(), PhotoCanvas.TOOL_CLONE)
        self.assertTrue(self.w._clone_tool_button.isChecked())
        # 离开后画笔圆环等状态清掉
        self.w._tabs.setCurrentIndex(0)
        self.app.processEvents()
        self.assertIsNone(self.c._clone_cursor)

    def test_alt_click_sets_source_and_drag_commits_with_undo(self):
        before_full = np.asarray(self.w._original_full).copy()
        before_hist = len(self.w._history)
        self.set_params(size=24, hardness=100, opacity=100)
        su, sv = self.px_norm(80, 80)   # 源：画面左上彩色区域
        tu, tv = self.px_norm(300, 200)  # 目标：画面右下
        # 没有取样点时点击：只提示，不落笔
        self.send(QEvent.MouseButtonPress, tu, tv)
        self.send(QEvent.MouseButtonRelease, tu, tv)
        self.app.processEvents()
        self.assertEqual(len(self.w._history), before_hist)
        self.assertTrue(np.array_equal(np.asarray(self.w._original_full), before_full))
        # Alt+点击设置取样点
        self.alt_click(su, sv)
        self.assertIsNotNone(self.w._clone_source)
        self.assertAlmostEqual(self.w._clone_source[0], su, places=3)
        self.assertIn("已设置", self.w._clone_source_label.text())
        self.assertIsNotNone(self.c.clone_source())
        # 拖动涂抹：拖动中进入实时预览状态，松手后落盘并记历史
        self.send(QEvent.MouseButtonPress, tu, tv)
        self.assertTrue(self.w._clone_stroke_active)
        self.send(QEvent.MouseMove, tu + 0.02, tv, button=Qt.NoButton, buttons=Qt.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.w._clone_stroke_active)
        self.send(QEvent.MouseButtonRelease, tu + 0.02, tv)
        self.app.processEvents()
        self.assertFalse(self.w._clone_stroke_active)
        self.assertEqual(self.w._history[self.w._history_index].label, "仿制图章")
        self.assertEqual(len(self.w._history), before_hist + 1)
        # 全分辨率底图的目标像素应等于复制过来的源像素
        full = np.asarray(self.w._original_full)
        orig = before_full
        tx, ty = int(tu * 400), int(tv * 300)
        sx, sy = int(su * 400), int(sv * 300)
        self.assertGreater(int(np.abs(full[ty, tx].astype(int) - orig[ty, tx].astype(int)).max()), 40,
                           "目标区域应从原色变成源区域的颜色")
        self.assertLessEqual(int(np.abs(full[ty, tx].astype(int) - orig[sy, sx].astype(int)).max()), 2,
                             "目标像素应等于复制过来的源像素")
        # 显示画面也更新了
        self.assertEqual(tuple(int(v) for v in np.asarray(self.w._current)[ty, tx]),
                         tuple(int(v) for v in full[ty, tx]))
        # 撤销恢复原图，重做恢复仿制结果
        self.w._undo()
        self.app.processEvents()
        self.assertTrue(np.array_equal(np.asarray(self.w._original_full), orig))
        self.w._redo()
        self.app.processEvents()
        self.assertTrue(np.array_equal(np.asarray(self.w._original_full), full))

    def test_hold_original_and_split_use_pristine_after_clone(self):
        w = self.w
        pristine_before = np.asarray(w._pristine_preview()).copy()
        base_before = np.asarray(w._original).copy()
        self.set_params(size=24, hardness=100, opacity=100)
        su, sv = self.px_norm(80, 80)
        tu, tv = self.px_norm(300, 200)
        self.alt_click(su, sv)
        self.drag([(tu, tv), (tu + 0.001, tv)])
        # 当前底图已被仿制修改，但最原始快照保持原样
        self.assertFalse(np.array_equal(np.asarray(w._original), base_before))
        self.assertTrue(np.array_equal(np.asarray(w._pristine_preview()), pristine_before))
        # 按住看原图：画布显示的是最原始图像，而不是被仿制后的底图
        w._show_original()
        self.app.processEvents()
        self.assertTrue(w._comparing)
        shown = pixmap_to_array(w._canvas._pixmap)
        self.assertTrue(np.array_equal(shown, pristine_before),
                        "按住看原图应显示未被仿制修改的最原始图像")
        tx, ty = int(tu * 400), int(tv * 300)
        self.assertNotEqual(tuple(int(v) for v in shown[ty, tx]),
                            tuple(int(v) for v in np.asarray(w._original)[ty, tx]))
        w._show_adjusted()
        self.app.processEvents()
        self.assertFalse(w._comparing)
        # 对比滑杆左侧也用最原始图像
        w._split_button.setChecked(True)
        self.app.processEvents()
        self.assertIs(w._split_compare_ref, w._pristine_preview())
        self.assertIs(w._split_compare_ref, w._pristine_ref[1])
        w._split_button.setChecked(False)
        self.app.processEvents()

    def test_split_slider_drags_in_portrait_mouse_mode(self):
        w = self.w
        portrait = os.path.join(self.tmp.name, "portrait.png")
        make_pattern(300, 500).save(portrait)
        self.assertTrue(w._load_image_path(portrait))
        self.app.processEvents()
        w._tabs.setCurrentIndex(0)  # 回到默认鼠标模式（TOOL_ZOOM）
        self.app.processEvents()
        self.assertEqual(self.c.tool(), PhotoCanvas.TOOL_ZOOM)
        self.assertLessEqual(self.c.zoom(), 1.001)
        w._split_button.setChecked(True)
        self.app.processEvents()
        self.assertTrue(self.c._split_enabled)
        self.assertIs(w._split_compare_ref, w._pristine_preview())
        dx, dy, dw, dh = self.c._display_rect
        self.assertLess(dw, dh, "应为竖屏显示")

        def send(kind, pos, button, buttons, mods=Qt.NoModifier):
            ev = QMouseEvent(kind, pos, button, buttons, mods)
            {QEvent.MouseButtonPress: self.c.mousePressEvent,
             QEvent.MouseMove: self.c.mouseMoveEvent,
             QEvent.MouseButtonRelease: self.c.mouseReleaseEvent}[kind](ev)

        # 适应窗口下按住手柄拖动：应改变分割比例（之前被 TOOL_ZOOM 提前返回拦住）
        hx = self.c._split_handle_x()
        p0 = QPointF(hx, dy + dh / 2)
        p1 = QPointF(hx + 45, dy + dh / 2)
        send(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton)
        self.assertTrue(self.c._split_dragging)
        send(QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton)
        send(QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton)
        self.assertFalse(self.c._split_dragging)
        self.assertAlmostEqual(self.c.split_ratio(), 0.5 + 45.0 / dw, places=2)

        # 放大后按住手柄也应优先拖滑杆而不是平移画面
        self.c.zoom_actual()
        self.app.processEvents()
        dx, dy, dw, dh = self.c._display_rect
        hx = self.c._split_handle_x()
        before = self.c.split_ratio()
        offset_before = self.c._offset
        p0 = QPointF(hx, dy + dh / 2)
        p2 = QPointF(hx - 40, dy + dh / 2)
        send(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton)
        self.assertTrue(self.c._split_dragging)
        self.assertFalse(self.c._pan_dragging)
        send(QEvent.MouseMove, p2, Qt.NoButton, Qt.LeftButton)
        send(QEvent.MouseButtonRelease, p2, Qt.LeftButton, Qt.NoButton)
        self.assertNotAlmostEqual(self.c.split_ratio(), before)
        self.assertEqual(self.c._offset, offset_before)
        w._split_button.setChecked(False)
        self.app.processEvents()

    def test_crop_and_undo_keep_pristine_aligned(self):
        w = self.w
        before = w._pristine_preview()
        before_arr = np.asarray(before).copy()
        w._crop_button.setChecked(True)
        self.app.processEvents()
        self.c.start_crop((50, 40, 200, 150), (0, 0))
        w._on_apply_crop()
        self.app.processEvents()
        after = w._pristine_preview()
        self.assertEqual(after.size, w._original.size)
        self.assertEqual(after.size, (200, 150))
        self.assertTrue(np.array_equal(np.asarray(after), before_arr[40:190, 50:250]),
                        "裁剪时最原始图像应同步按同框裁剪")
        w._undo()
        self.app.processEvents()
        self.assertEqual(w._pristine_preview().size, before.size)
        self.assertTrue(np.array_equal(np.asarray(w._pristine_preview()), before_arr),
                        "撤销裁剪后最原始图像应恢复")

    def test_rotate_and_outpaint_keep_pristine_aligned(self):
        w = self.w
        from engine.transform import apply_transform
        before = w._pristine_preview()
        before_arr = np.asarray(before).copy()
        w._on_image_transform(90)
        self.app.processEvents()
        p = w._pristine_preview()
        self.assertEqual(p.size, w._original.size)
        self.assertEqual(p.size, (300, 400))
        expected, _ = apply_transform(before, 90)
        self.assertTrue(np.array_equal(np.asarray(p), np.asarray(expected)),
                        "旋转时最原始图像应同步旋转")
        # 扩图垫边：原图居中、四周补黑，尺寸与扩图后的底图对齐
        w._original_full = None  # 只校验垫边逻辑本身
        w._pristine_ref = self._pristine_ref_backup = (before, before, before)
        w._pad_pristine_for_outpaint(20, 10)
        padded = w._pristine_ref[1]
        self.assertEqual(padded.size, (before.width + 40, before.height + 20))
        self.assertTrue(np.array_equal(np.asarray(padded)[10:10 + before.height, 20:20 + before.width],
                                       before_arr))
        self.assertEqual(tuple(int(v) for v in np.asarray(padded)[0, 0]), (0, 0, 0))

    def test_aligned_keeps_offset_across_strokes(self):
        self.set_params(size=14, hardness=100, opacity=100)
        src_u, src_v = self.px_norm(60, 60)
        t1_u, t1_v = self.px_norm(260, 60)
        t2_u, t2_v = self.px_norm(260, 200)
        self.alt_click(src_u, src_v)
        before = np.asarray(self.w._original_full).copy()
        self.drag([(t1_u, t1_v), (t1_u + 0.001, t1_v)])
        # 对齐偏移 = 源 - 第一笔起点；第二笔从新位置起笔但沿用该偏移
        self.drag([(t2_u, t2_v), (t2_u + 0.001, t2_v)])
        after = np.asarray(self.w._original_full)
        # 第二笔目标 (260,200) 取样到 (60,200)，应复制该处原色
        self.assertEqual(tuple(int(v) for v in after[200, 260]),
                         tuple(int(v) for v in before[200, 60]))
        self.assertNotEqual(tuple(int(v) for v in after[200, 260]),
                            tuple(int(v) for v in before[60, 60]))

    def test_unaligned_restarts_from_source_each_stroke(self):
        self.w._clone_aligned_check.setChecked(False)
        self.set_params(size=14, hardness=100, opacity=100)
        src_u, src_v = self.px_norm(60, 60)
        t1_u, t1_v = self.px_norm(260, 60)
        t2_u, t2_v = self.px_norm(260, 200)
        self.alt_click(src_u, src_v)
        before = np.asarray(self.w._original_full).copy()
        self.drag([(t1_u, t1_v), (t1_u + 0.001, t1_v)])
        self.drag([(t2_u, t2_v), (t2_u + 0.001, t2_v)])
        after = np.asarray(self.w._original_full)
        # 未对齐：每一笔都从取样点重新开始 → 第二笔复制 (60,60) 的颜色
        self.assertEqual(tuple(int(v) for v in after[200, 260]),
                         tuple(int(v) for v in before[60, 60]))

    def test_clear_source_button_resets_marker(self):
        self.alt_click(*self.px_norm(60, 60))
        self.assertIsNotNone(self.w._clone_source)
        self.w._clone_clear_source_button.click()
        self.app.processEvents()
        self.assertIsNone(self.w._clone_source)
        self.assertIsNone(self.c.clone_source())
        self.assertIn("未设置", self.w._clone_source_label.text())
        # 清掉后拖动不会改图
        before = np.asarray(self.w._original_full).copy()
        self.drag([self.px_norm(200, 150), self.px_norm(220, 150)])
        self.assertTrue(np.array_equal(np.asarray(self.w._original_full), before))

    def test_clone_respects_adjustments_and_export_base(self):
        self.w._sliders["brightness"].setValue(40)
        self.app.processEvents()
        self.set_params(size=24, hardness=100, opacity=100)
        su, sv = self.px_norm(70, 70)
        tu, tv = self.px_norm(300, 220)
        self.alt_click(su, sv)
        self.drag([(tu, tv), (tu + 0.001, tv)])
        # 全分辨率导出结果中，目标与源（经过同样调色后）颜色一致
        exported = np.asarray(self.w._apply_adjustments(self.w._original_full))
        tx, ty = int(tu * 400), int(tv * 300)
        sx, sy = int(su * 400), int(sv * 300)
        self.assertLess(int(np.abs(exported[ty, tx].astype(int) - exported[sy, sx].astype(int)).max()), 12)
        self.assertGreater(int(exported[ty, tx, 0]), 30, "调色后的仿制结果应保留亮度调整")

    def test_load_new_image_clears_clone_source(self):
        self.alt_click(*self.px_norm(60, 60))
        self.assertIsNotNone(self.w._clone_source)
        other = os.path.join(self.tmp.name, "other.png")
        make_pattern(320, 240).save(other)
        self.assertTrue(self.w._load_image_path(other))
        self.app.processEvents()
        self.assertIsNone(self.w._clone_source)
        self.assertIsNone(self.c.clone_source())
        self.assertEqual(self.w._clone_tool_button.isChecked(), self.c.tool() == PhotoCanvas.TOOL_CLONE)


class CloneCanvasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _canvas(self):
        canvas = PhotoCanvas()
        canvas.resize(800, 600)
        canvas.set_image(make_pattern())
        return canvas

    def test_clone_canvas_signals_and_markers(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_CLONE)
        picked, starts, moves, finished, needs = [], [], [], [], []
        canvas.cloneSourcePicked.connect(lambda u, v: picked.append((u, v)))
        canvas.cloneStrokeStarted.connect(lambda u, v: starts.append((u, v)))
        canvas.cloneStrokeMoved.connect(lambda u, v: moves.append((u, v)))
        canvas.cloneStrokeFinished.connect(lambda: finished.append(1))
        canvas.cloneNeedsSource.connect(lambda: needs.append(1))
        dx, dy, dw, dh = canvas._display_rect

        def pos(u, v):
            return QPointF(dx + u * dw, dy + v * dh)

        def send(kind, p, mods=Qt.NoModifier, button=Qt.LeftButton, buttons=Qt.LeftButton):
            ev = QMouseEvent(kind, p, button, buttons, mods)
            getattr(canvas, {QEvent.MouseButtonPress: "mousePressEvent",
                             QEvent.MouseMove: "mouseMoveEvent",
                             QEvent.MouseButtonRelease: "mouseReleaseEvent"}[kind])(ev)

        # 无取样点时提示
        send(QEvent.MouseButtonPress, pos(0.5, 0.5))
        send(QEvent.MouseButtonRelease, pos(0.5, 0.5))
        self.assertEqual(len(needs), 1)
        self.assertEqual(starts, [])
        # Alt+点击取源
        send(QEvent.MouseButtonPress, pos(0.25, 0.3), mods=Qt.AltModifier)
        send(QEvent.MouseButtonRelease, pos(0.25, 0.3), mods=Qt.AltModifier)
        self.assertEqual(len(picked), 1)
        self.assertAlmostEqual(picked[0][0], 0.25, places=2)
        self.assertAlmostEqual(picked[0][1], 0.3, places=2)
        self.assertIsNone(canvas.mask(), "仿制图章不应触碰蒙版")
        canvas.set_clone_source(*picked[0])
        canvas.set_clone_radius(0.05)
        # 拖动涂抹
        send(QEvent.MouseButtonPress, pos(0.6, 0.6))
        send(QEvent.MouseMove, pos(0.62, 0.6), button=Qt.NoButton, buttons=Qt.LeftButton)
        send(QEvent.MouseMove, pos(0.65, 0.62), button=Qt.NoButton, buttons=Qt.LeftButton)
        send(QEvent.MouseButtonRelease, pos(0.65, 0.62))
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(moves), 2)
        self.assertEqual(len(finished), 1)
        self.assertIsNone(canvas.mask())
        self.app.processEvents()
        canvas.grab()  # 画圆环/取样标记不应报错

    def test_split_handle_release_in_clone_tool_does_not_stick(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_CLONE)
        canvas.set_compare_image(make_pattern())
        canvas.set_split_enabled(True)
        self.assertIsNone(canvas.mask())
        dx, dy, dw, dh = canvas._display_rect
        hx = canvas._split_handle_x()
        p0 = QPointF(hx, dy + dh / 2)
        p1 = QPointF(hx + 30, dy + dh / 2)
        finished = []
        canvas.cloneStrokeFinished.connect(lambda: finished.append(1))
        canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, p0, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        self.assertTrue(canvas._split_dragging)
        self.assertFalse(canvas._clone_dragging)
        canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, p1, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
        canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, p1, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
        self.assertFalse(canvas._split_dragging, "松手后滑杆拖动状态应清除，不能粘住鼠标")
        self.assertEqual(finished, [])
        self.assertAlmostEqual(canvas.split_ratio(), 0.5 + 30.0 / dw, places=2)

    def test_middle_button_pans_in_clone_mode(self):
        canvas = self._canvas()
        canvas.set_tool(PhotoCanvas.TOOL_CLONE)
        canvas.zoom_at(2.0)
        before = canvas._offset
        pos = QPointF(canvas.width() / 2, canvas.height() / 2)
        press = QMouseEvent(QEvent.MouseButtonPress, pos, Qt.MiddleButton, Qt.MiddleButton, Qt.NoModifier)
        move = QMouseEvent(QEvent.MouseMove, QPointF(pos.x() + 40, pos.y() + 25),
                           Qt.NoButton, Qt.MiddleButton, Qt.NoModifier)
        release = QMouseEvent(QEvent.MouseButtonRelease, QPointF(pos.x() + 40, pos.y() + 25),
                              Qt.MiddleButton, Qt.NoButton, Qt.NoModifier)
        canvas.mousePressEvent(press)
        canvas.mouseMoveEvent(move)
        canvas.mouseReleaseEvent(release)
        self.assertNotEqual(canvas._offset, before)
        self.assertFalse(canvas._mask is not None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
