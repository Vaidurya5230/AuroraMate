"""防误触滑块：只有点击/拖动（激活）后才响应鼠标滚轮。

默认 QSlider 只要鼠标悬停就会吃掉滚轮事件，滚动调整页时极易误改参数。
本控件在未激活时把滚轮主动交给父级 QScrollArea 滚动页面；
点一下滑块或拖动它之后才允许滚轮微调，点击别的控件立即解除激活。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea, QApplication, QSlider


class AdjustSlider(QSlider):
    def __init__(self, orientation: Qt.Orientation = Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self._wheel_armed = False

    def disarm(self):
        self._wheel_armed = False

    def mousePressEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)
        self._wheel_armed = True
        super().mousePressEvent(event)

    def focusInEvent(self, event):
        self._wheel_armed = True
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._wheel_armed = False
        super().focusOutEvent(event)

    def wheelEvent(self, event):
        if self._wheel_armed and self.hasFocus():
            super().wheelEvent(event)
            return
        # 主动把滚轮转给最近的滚动容器，避免浏览页面时误改滑块
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                forwarded = QWheelEvent(
                    event.position(), event.globalPosition(),
                    event.pixelDelta(), event.angleDelta(),
                    event.buttons(), event.modifiers(),
                    event.phase(), event.inverted(),
                )
                QApplication.sendEvent(parent.viewport(), forwarded)
                event.accept()
                return
            parent = parent.parentWidget()
        event.ignore()


class WheelArmGuard(QObject):
    """监听全局鼠标按下：点到滑块以外的任何控件，就解除所有滑块的滚轮激活。"""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self._window = window

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseButtonPress:
            for slider in self._window.findChildren(AdjustSlider):
                if slider is not obj:
                    slider.disarm()
        return False


def install_wheel_arm_guard(window):
    """给窗口安装全局滑块激活守卫，返回 guard 供窗口持有引用。"""
    guard = WheelArmGuard(window)
    app = QApplication.instance()
    if app is not None:
        app.installEventFilter(guard)
    return guard
