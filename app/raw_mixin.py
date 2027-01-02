"""RAW 解码参数交互（mixin）。

从 main_window.py 拆出：打开 RAW、白平衡/曝光/高光/胶片曲线/去马赛克控件、
参数变更后的快速预览与全分辨率重解码。
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication, QMessageBox

from engine.preview import make_preview


class RawMixin:

    # ---------- RAW 处理 ----------

    def _open_raw(self, path):
        """打开 RAW：按默认参数解码，参数随后在「调整」页里实时改。"""
        try:
            from engine import raw as rawmod
        except ImportError as e:
            QMessageBox.warning(self, "无法读取 RAW", f"缺少 rawpy 依赖：\n{e}")
            return False
        try:
            info = rawmod.probe(path)
        except Exception as e:
            QMessageBox.warning(self, "无法读取 RAW", f"这张 RAW 无法解码：\n{e}")
            return False

        params = rawmod.RawParams()  # 默认参数，打开后再用调整页细调
        if not self._decode_raw(path, params):
            return False
        self._raw_path = path
        self._raw_params = params
        self._raw_info = str(info)
        self._raw_action.setEnabled(True)
        return True

    def _update_raw_labels(self):
        """把 RAW 滑块的整数值显示成带单位的文本。"""
        self._raw_labels["exposure"].setText(
            f"{self._raw_sliders['exposure'].value() / 10:+.1f} EV")
        self._raw_labels["highlight_recover"].setText(
            f"{self._raw_sliders['highlight_recover'].value()}%")
        self._raw_labels["tone_strength"].setText(
            f"{self._raw_sliders['tone_strength'].value()}%")

    def _set_raw_controls(self, params):
        """把一组 RawParams 写回调整页控件（不触发重解码）。"""
        from engine.raw import DEMOSAIC_MODES, RawParams, WB_MODES
        p = params or RawParams()
        idx = WB_MODES.index(p.white_balance) if p.white_balance in WB_MODES else 0
        self._raw_wb_combo.blockSignals(True)
        self._raw_wb_combo.setCurrentIndex(idx)
        self._raw_wb_combo.blockSignals(False)
        didx = DEMOSAIC_MODES.index(p.demosaic) if p.demosaic in DEMOSAIC_MODES else 0
        self._raw_demosaic_combo.blockSignals(True)
        self._raw_demosaic_combo.setCurrentIndex(didx)
        self._raw_demosaic_combo.blockSignals(False)
        values = {
            "exposure": int(round(p.exposure * 10)),
            "highlight_recover": int(round(p.highlight_recover * 100)),
            "tone_strength": int(round(p.tone_strength * 100)),
        }
        for key, value in values.items():
            slider = self._raw_sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self._update_raw_labels()

    def _current_raw_params(self):
        """从调整页控件读出当前 RAW 参数；非 RAW 返回 None。"""
        if not self._raw_path:
            return None
        from engine.raw import RawParams
        return RawParams(
            white_balance=self._raw_wb_combo.currentData(),
            exposure=self._raw_sliders["exposure"].value() / 10.0,
            highlight_recover=self._raw_sliders["highlight_recover"].value() / 100.0,
            tone_strength=self._raw_sliders["tone_strength"].value() / 100.0,
            demosaic=self._raw_demosaic_combo.currentData(),
        )

    @staticmethod
    def _raw_equal(a, b):
        if a is None or b is None:
            return a is b
        return (a.white_balance == b.white_balance and a.exposure == b.exposure
                and a.highlight_recover == b.highlight_recover
                and a.tone_strength == b.tone_strength
                and getattr(a, "demosaic", "ahd") == getattr(b, "demosaic", "ahd"))

    @staticmethod
    def _describe_raw_change(old, new):
        from engine.raw import DEMOSAIC_LABELS, WB_LABELS
        parts = []
        if old.white_balance != new.white_balance:
            parts.append(
                f"白平衡 {WB_LABELS[old.white_balance]}→{WB_LABELS[new.white_balance]}"
            )
        if old.exposure != new.exposure:
            parts.append(f"曝光 {new.exposure - old.exposure:+.1f} EV")
        if old.highlight_recover != new.highlight_recover:
            parts.append(f"高光 {(new.highlight_recover - old.highlight_recover) * 100:+.0f}%")
        if old.tone_strength != new.tone_strength:
            parts.append(f"胶片曲线 {(new.tone_strength - old.tone_strength) * 100:+.0f}%")
        old_d = getattr(old, "demosaic", "ahd")
        new_d = getattr(new, "demosaic", "ahd")
        if old_d != new_d:
            parts.append(
                f"去马赛克 {DEMOSAIC_LABELS.get(old_d, old_d)}→{DEMOSAIC_LABELS.get(new_d, new_d)}"
            )
        return "RAW：" + ("，".join(parts) if parts else "参数调整")

    def _reprocess_raw(self, quick=False):
        """按调整页当前参数重新解码 RAW。quick=True 用半尺寸做拖动预览。"""
        if not self._raw_path:
            return
        params = self._current_raw_params()
        self.statusBar().showMessage(
            "RAW 预览更新中..." if quick else "正在按新参数解码 RAW...")
        QApplication.processEvents()
        try:
            from engine.raw import load_raw
            if quick:
                from PIL import Image as PILImage
                preview = load_raw(self._raw_path, params, half_size=True)
                preview = preview.resize(self._original.size, PILImage.BILINEAR)
                self._original = preview
                self._original_fast = make_preview(preview, max_edge=700)
            else:
                self._original_full = load_raw(self._raw_path, params)
                self._original = make_preview(self._original_full)
                self._original_fast = make_preview(self._original_full, max_edge=700)
            self._invalidate_depth_state(clear_focus=False)  # RAW 解码变了，景深需重算
            if hasattr(self, "_reset_clone_state"):
                self._reset_clone_state(clear_source=False)
            self._ai_image_id = None  # 图像内容变了，下次 AI 选区重新 set_image
            self._render()
        except Exception as e:
            QMessageBox.warning(self, "RAW 重新解码失败", str(e))
            self.statusBar().showMessage(f"RAW 重新解码失败：{e}")

    def _on_raw_wb_changed(self, *_):
        if not self._raw_path:
            return
        old = self._raw_params
        self._reprocess_raw(quick=False)
        self._raw_params = self._current_raw_params()
        self._snapshot(self._describe_raw_change(old, self._raw_params))

    def _on_raw_slider_pressed(self):
        self._raw_drag_start = self._current_raw_params()
        self._interacting = True

    def _on_raw_slider_changed(self, _value):
        self._update_raw_labels()
        if not self._raw_path:
            return
        if self._raw_drag_start is not None:
            self._raw_timer.start()  # 鼠标拖动：250ms 后做半尺寸预览
            return
        # 键盘方向键改值没有 pressed/released 信号，直接全尺寸重解码并记历史
        old = self._raw_params
        self._reprocess_raw(quick=False)
        self._raw_params = self._current_raw_params()
        self._snapshot(self._describe_raw_change(old, self._raw_params))

    def _on_raw_slider_released(self):
        self._raw_timer.stop()
        self._interacting = False
        old = self._raw_drag_start
        self._raw_drag_start = None
        if not self._raw_path or old is None:
            return
        self._reprocess_raw(quick=False)
        current = self._current_raw_params()
        self._raw_params = current
        self._snapshot(self._describe_raw_change(old, current))

    def _decode_raw(self, path, params):
        """按给定参数解码 RAW，成功后替换当前图像。"""
        from engine.raw import load_raw
        self.statusBar().showMessage("正在解码 RAW（16-bit 线性处理）...")
        QApplication.processEvents()
        try:
            self._original_full = load_raw(path, params)
        except Exception as e:
            QMessageBox.warning(self, "RAW 解码失败", str(e))
            return False
        return True

    def _goto_raw_adjustments(self):
        """菜单入口：直接切到调整页的 RAW 参数区，不再弹对话框。"""
        if not self._raw_path:
            QMessageBox.information(self, "提示", "当前打开的不是 RAW 文件。")
            return
        self._tabs.setCurrentIndex(0)
        self._raw_group.setFocus()
        self.statusBar().showMessage(f"RAW 参数已在调整页顶部：{self._raw_info}")
