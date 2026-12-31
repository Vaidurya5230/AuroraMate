"""滤镜（LUT）管理交互（mixin）。

从 main_window.py 拆出：用户 LUT 目录复制、刷新列表、滤镜选择与强度。
所有 self.* 属性仍由 MainWindow 持有，接口与行为保持不变。
"""

from __future__ import annotations

import os
import shutil

from PySide6.QtCore import QStandardPaths, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox


class LutMixin:

    # ---------- 滤镜 ----------

    def _get_user_luts_dir(self):
        """用户自定义 LUT 目录：文档/AuroraMate/LUTs，打包成 exe 后仍可写。"""
        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        if not docs:
            docs = os.path.expanduser("~")
        return os.path.normpath(os.path.join(docs, "AuroraMate", "LUTs"))

    def _builtin_luts_dir(self):
        """程序自带的 5 款 LUT 只读源目录（打包后在 _MEIPASS 里）。"""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "resources", "luts")

    def _seed_builtin_luts(self):
        """把内置 LUT 补进用户目录：只复制缺失文件，不覆盖用户改过的。"""
        src = self._builtin_luts_dir()
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
            for name in sorted(os.listdir(src)):
                if not name.lower().endswith(".cube"):
                    continue
                dst = os.path.join(self._user_luts_dir, name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(src, name), dst)
            marker = os.path.join(self._user_luts_dir, ".auroramate_seeded")
            if not os.path.exists(marker):
                with open(marker, "w", encoding="utf-8") as fh:
                    fh.write("AuroraMate 已复制默认滤镜到本文件夹，可自由修改或删除。\n")
        except Exception as e:
            self.statusBar().showMessage(f"初始化滤镜文件夹失败：{e}")

    def _restore_default_luts(self):
        """把被删掉的内置滤镜复制回来，已存在的同名文件不覆盖。"""
        src = self._builtin_luts_dir()
        restored = 0
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
            for name in sorted(os.listdir(src)):
                if not name.lower().endswith(".cube"):
                    continue
                dst = os.path.join(self._user_luts_dir, name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(src, name), dst)
                    restored += 1
        except Exception as e:
            QMessageBox.warning(self, "恢复默认滤镜失败", str(e))
            return
        self._load_filter_presets()
        QMessageBox.information(
            self, "恢复默认滤镜",
            f"已恢复 {restored} 个默认滤镜。\n已存在的同名文件保持原样，未被覆盖。"
        )

    def _open_luts_folder(self):
        """打开（必要时先创建）用户 LUT 文件夹。"""
        try:
            os.makedirs(self._user_luts_dir, exist_ok=True)
        except Exception as e:
            QMessageBox.warning(self, "无法创建 LUT 文件夹", f"{self._user_luts_dir}\n\n{e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(self._user_luts_dir))
        self.statusBar().showMessage(f"LUT 文件夹：{self._user_luts_dir}")

    def _on_refresh_luts(self):
        """重新扫描用户 LUT 目录，不用重启即可套用改动。"""
        previous = self._filter_name
        self._load_filter_presets()
        count = len(self._luts)
        if previous and previous not in self._luts:
            QMessageBox.information(
                self, "滤镜列表已刷新",
                f"已加载 {count} 个滤镜预设。\n\n之前使用的「{previous}」文件已不在，滤镜已取消。",
            )
        else:
            self.statusBar().showMessage(f"滤镜列表已刷新：共 {count} 个预设")
        self._render()

    def _load_filter_presets(self):
        """只扫描用户 LUT 目录；内置 5 款首次启动时已复制进去。"""
        user_dir = self._user_luts_dir
        try:
            os.makedirs(user_dir, exist_ok=True)
        except Exception:
            pass
        self._seed_builtin_luts()

        keep = self._filter_name
        try:
            from engine.lut import load_luts
            presets = load_luts(user_dir)
        except Exception as e:
            presets = []
            self.statusBar().showMessage(f"滤镜预设加载失败：{e}")

        self._luts = {name: lut for name, lut in presets}

        self._filter_list.blockSignals(True)
        self._filter_list.clear()
        for name in self._luts:
            self._filter_list.addItem(name)
        if not self._luts:
            self._filter_list.addItem("（滤镜文件夹里没有 .cube，点「恢复默认」或「打开文件夹」）")
            self._filter_list.setEnabled(False)
        else:
            self._filter_list.setEnabled(True)

        if keep in self._luts:
            items = self._filter_list.findItems(keep, Qt.MatchExactly)
            if items:
                self._filter_list.setCurrentItem(items[0])
            self._filter_name = keep  # 刷新不改变当前已套用的滤镜
        else:
            self._filter_list.setCurrentRow(-1)
            self._filter_name = None
            self._filter_strength_slider.blockSignals(True)
            self._filter_strength_slider.setValue(0)
            self._filter_strength_slider.blockSignals(False)
            self._filter_strength_label.setText("强度: 0%")
        self._filter_list.blockSignals(False)

        # 加载闸门：轴顺序异常的 LUT 仍可选用，但要在界面上明确提示
        from engine.lut import validate_lut
        bad = [name for name, lut in self._luts.items() if not validate_lut(lut)[0]]
        hint = ("内置 5 款来自 spektrafilm（CC BY-SA 4.0），另有 8 款由 AuroraMate 程序化生成；"
                "全部在用户目录，可直接增删 .cube 后点「刷新」。")
        if bad:
            hint += "\n检测到轴顺序可能异常：" + "、".join(bad) + "（建议换用其他滤镜）"
        self._luts_hint.setText(hint)

    def _get_lut(self, name):
        if not name:
            return None
        return self._luts.get(name)

    def _current_filter(self):
        if self._filter_name is None:
            return None
        return (self._filter_name, self._filter_strength_slider.value())

    def _on_filter_selected(self, current, previous):
        if current is None or not self._luts:
            return
        name = current.text()
        if name not in self._luts:
            return
        self._filter_name = name
        self._filter_strength_slider.blockSignals(True)
        self._filter_strength_slider.setValue(10)
        self._filter_strength_slider.blockSignals(False)
        self._filter_strength_label.setText("强度: 10%")
        self._render()
        self._snapshot(f"滤镜：{name}")

    def _on_filter_pressed(self):
        self._filter_pressed_value = self._filter_strength_slider.value()
        self._interacting = True

    def _on_filter_strength_changed(self, value):
        self._filter_strength_label.setText(f"强度: {value}%")
        if self._interacting:
            self._request_render()
        else:
            self._render()

    def _on_filter_released(self):
        self._interacting = False
        self._render_timer.stop()
        self._render()
        value = self._filter_strength_slider.value()
        if getattr(self, "_filter_pressed_value", value) != value and self._filter_name:
            self._snapshot(f"滤镜强度：{self._filter_name} {value}%")

    def _clear_filter(self):
        if self._filter_name is None:
            return
        self._filter_list.blockSignals(True)
        self._filter_list.setCurrentRow(-1)
        self._filter_list.blockSignals(False)
        self._filter_name = None
        self._filter_strength_slider.blockSignals(True)
        self._filter_strength_slider.setValue(0)
        self._filter_strength_slider.blockSignals(False)
        self._filter_strength_label.setText("强度: 0%")
        self._render()
        self._snapshot("清除滤镜")

    def _restore_filter(self, value):
        """从历史恢复滤镜状态（value 是 (名字, 强度) 或 None）。"""
        self._filter_list.blockSignals(True)
        self._filter_strength_slider.blockSignals(True)
        if value is None:
            self._filter_name = None
            self._filter_list.setCurrentRow(-1)
            self._filter_strength_slider.setValue(0)
            self._filter_strength_label.setText("强度: 0%")
        else:
            name, strength = value
            self._filter_name = name if name in self._luts else None
            items = self._filter_list.findItems(name, Qt.MatchExactly) if self._filter_name else []
            if items:
                self._filter_list.setCurrentItem(items[0])
            else:
                self._filter_list.setCurrentRow(-1)
            self._filter_strength_slider.setValue(int(strength))
            self._filter_strength_label.setText(f"强度: {int(strength)}%")
        self._filter_list.blockSignals(False)
        self._filter_strength_slider.blockSignals(False)
