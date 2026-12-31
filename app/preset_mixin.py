"""调色配方管理交互（mixin）。

从 main_window.py 拆出：配方列表、保存/删除/套用、JSON 导入导出、
复制粘贴调整参数。所有 self.* 属性仍由 MainWindow 持有。
"""

from __future__ import annotations

import os

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QMessageBox,
)

from .settings import get_last_dir, set_last_dir
from .ui_constants import ADJUSTMENTS


class PresetMixin:

    # ---------- 调色配方 ----------

    def _load_preset_list(self, keep=None, reset_selection=False):
        """扫描用户配方目录，填入下拉框。

        keep 是要保持选中的配方名；reset_selection=True 时回到「选择配方...」。
        保存/删除后要重置，否则用户改了参数再选同一个配方不会触发信号。
        """
        from engine.presets import list_presets
        if keep is None and not reset_selection:
            keep = self._preset_choice.currentData()
        try:
            self._presets = dict(list_presets(self._user_presets_dir))
        except OSError:
            self._presets = {}
        self._preset_choice.blockSignals(True)
        self._preset_choice.clear()
        self._preset_choice.addItem("选择配方...", None)
        for name in self._presets:
            self._preset_choice.addItem(name, name)
        index = self._preset_choice.findData(keep) if keep else 0
        self._preset_choice.setCurrentIndex(index)
        self._preset_choice.blockSignals(False)
        self._delete_preset_button.setEnabled(index > 0)

    def _save_current_preset(self):
        """把当前全部参数存成配方文件。"""
        from engine.presets import make_preset, save_preset
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片，再保存配方。")
            return
        name, ok = QInputDialog.getText(
            self, "保存调色配方", "配方名称：", text="我的配方"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        payload = self._current_recipe_payload(name)
        try:
            path = save_preset(payload, self._user_presets_dir)
        except OSError as e:
            QMessageBox.warning(self, "保存失败", f"无法写入配方：\n{e}")
            return
        self._load_preset_list(reset_selection=True)
        self.statusBar().showMessage(f"配方已保存：{path}（在下拉框里选它即可套用）")

    def _current_recipe_payload(self, name="我的配方"):
        """把当前全部参数打包成配方字典（保存/导出/复制剪贴板共用）。"""
        from engine.presets import make_preset
        state = self._current_state()
        return make_preset(
            name, state[:5], state[5:], self._current_local(),
            self._current_filter(), self._current_raw_params(),
            hsl=self._current_hsl(), wb_gains=self._wb_gains,
            effects=self._current_effects(), extra=self._current_extra(),
        )

    def _import_preset(self):
        """从外部 JSON 文件导入调色配方到配方列表。"""
        from engine.presets import load_preset, safe_filename, save_preset
        path, _ = QFileDialog.getOpenFileName(
            self, "导入调色配方", get_last_dir(), "配方 JSON (*.json)"
        )
        if not path:
            return
        try:
            preset = load_preset(path)
        except ValueError as e:
            QMessageBox.warning(self, "导入配方失败", str(e))
            return
        target = os.path.join(
            self._user_presets_dir, safe_filename(preset["name"]) + ".json"
        )
        if os.path.exists(target):
            answer = QMessageBox.question(
                self, "导入配方",
                f"配方「{preset['name']}」已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        try:
            save_preset(preset, self._user_presets_dir)
        except OSError as e:
            QMessageBox.warning(self, "导入配方失败", f"无法写入配方：\n{e}")
            return
        set_last_dir(path)
        self._load_preset_list(keep=preset["name"])
        self.statusBar().showMessage(f"已导入配方：{preset['name']}")

    def _export_preset(self):
        """把当前全部参数导出成 JSON 文件。"""
        from engine.presets import export_preset, safe_filename
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片，再导出当前配方。")
            return
        name = self._preset_choice.currentData() or "我的配方"
        filename = safe_filename(name) + ".json"
        last = get_last_dir()
        initial = os.path.join(last, filename) if last else filename
        path, _ = QFileDialog.getSaveFileName(
            self, "导出调色配方", initial, "配方 JSON (*.json)"
        )
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            export_preset(self._current_recipe_payload(name), path)
        except OSError as e:
            QMessageBox.warning(self, "导出配方失败", f"无法写入：\n{e}")
            return
        set_last_dir(path)
        self.statusBar().showMessage(f"已导出配方：{path}")

    def _copy_adjustments(self):
        """把当前全部调整参数以 JSON 文本复制到剪贴板。"""
        import json
        if self._original_full is None:
            self.statusBar().showMessage("请先打开一张照片，再复制调整参数。")
            return
        payload = self._current_recipe_payload("复制的调整参数")
        QApplication.clipboard().setText(json.dumps(payload, ensure_ascii=False, indent=2))
        self.statusBar().showMessage(
            "已复制当前调整参数（在另一张照片按 Ctrl+Shift+V 粘贴）"
        )

    def _paste_adjustments(self):
        """从剪贴板读取调整参数 JSON 并套用到当前照片（记入历史可撤销）。"""
        import json
        if self._original_full is None:
            QMessageBox.information(self, "提示", "请先打开一张照片，再粘贴调整参数。")
            return
        text = QApplication.clipboard().text().strip()
        if not text:
            QMessageBox.information(self, "粘贴调整参数", "剪贴板里没有调整参数。")
            return
        from engine.presets import normalize_payload
        try:
            payload = normalize_payload(json.loads(text))
        except Exception:
            QMessageBox.warning(
                self, "粘贴调整参数",
                "剪贴板内容不是有效的 AuroraMate 调整参数（应为复制调整参数或导出的配方 JSON）。",
            )
            return
        self._apply_preset_payload(
            payload, "粘贴调整参数", "已粘贴调整参数（可 Ctrl+Z 撤销）"
        )

    def _delete_current_preset(self):
        from engine.presets import delete_preset
        name = self._preset_choice.currentData()
        if not name:
            return
        answer = QMessageBox.question(
            self, "删除配方", f"确定删除配方「{name}」？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        if delete_preset(name, self._user_presets_dir):
            self._load_preset_list(reset_selection=True)
            self.statusBar().showMessage(f"已删除配方：{name}")
        else:
            QMessageBox.warning(self, "删除失败", "文件不存在或无法删除。")

    def _on_preset_choice_changed(self, _index):
        name = self._preset_choice.currentData()
        self._delete_preset_button.setEnabled(bool(name))
        if name:
            self._apply_preset(name)

    def _apply_preset(self, name):
        """把配方套到当前照片；记入历史，可撤销。"""
        from engine.presets import load_preset
        path = self._presets.get(name)
        if not path:
            return
        try:
            preset = load_preset(path)
        except ValueError as e:
            QMessageBox.warning(self, "配方读取失败", str(e))
            return
        self._apply_preset_payload(
            preset, f"套用配方：{name}", f"已套用配方：{name}（可 Ctrl+Z 撤销）"
        )

    def _apply_preset_payload(self, preset, history_label, status_text):
        """把一份完整配方字典套用到当前照片（配方/粘贴调整参数共用）。"""
        state = preset["adjust"] + preset["tones"]
        for (_n, key, _lo, _hi), value in zip(ADJUSTMENTS, state[:5]):
            slider = self._sliders[key]
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
            self._labels[key].setText(str(value))
        self._update_temperature_label()
        self._histogram.set_tones(*state[5:])
        self._restore_local(preset["local"])
        self._restore_hsl(preset["hsl"])
        self._restore_wb_gains(preset["wb_gains"])
        self._restore_effects(preset["effects"])
        self._restore_extra(preset.get("extra"))
        self._restore_filter(preset["filter"])

        raw = preset["raw"]
        if raw is not None:
            from engine.raw import RawParams
            params = RawParams(**raw)
            self._set_raw_controls(params)
            if self._raw_path:
                self._raw_params = params
                self._reprocess_raw(quick=False)
            else:
                self.statusBar().showMessage(
                    "配方里的 RAW 参数已载入控件（当前不是 RAW，暂不生效）"
                )

        self._local_drag_start = None
        self._hsl_drag_start = None
        self._render()
        self._snapshot(history_label, force=True)
        self.statusBar().showMessage(status_text)
