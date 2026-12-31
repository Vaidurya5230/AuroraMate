"""多蒙版数据模型（app 层，纯数据不依赖 Qt）。

每个蒙版层包含：
- name: 显示名称（默认「蒙版 1」「蒙版 2」…）
- mask: 与预览图同尺寸的 0~1 浮点数组，或 None
- local: 该蒙版独立的局部调整五项（与全局顺序一致）
- visible: 是否参与渲染/导出

画布的绘制工具始终编辑「当前选中层」的数组，其他层保持不动；
渲染时按列表顺序依次把各层的局部调整混合回画面。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ZERO_LOCAL = (0, 0, 0, 0, 0)


@dataclass
class MaskLayer:
    name: str
    mask: object = None  # numpy.ndarray(float32) 或 None
    local: tuple = ZERO_LOCAL
    visible: bool = True

    def clone(self) -> "MaskLayer":
        """深拷贝蒙版数组，历史快照与撤销恢复时避免互相影响。"""
        mask = None if self.mask is None else np.array(self.mask, dtype=np.float32)
        return MaskLayer(self.name, mask, tuple(self.local), bool(self.visible))

    def has_adjustment(self) -> bool:
        """是否会影响画面：可见、有蒙版、且至少一项局部参数非零。"""
        return (
            bool(self.visible)
            and self.mask is not None
            and any(int(v) for v in self.local)
        )


def clone_layers(layers) -> list:
    """整组深拷贝；None 视为空列表。"""
    return [layer.clone() for layer in (layers or []) if layer is not None]


def layers_equal(a, b) -> bool:
    """比较两组蒙版层是否完全一致（名称/可见性/局部参数/蒙版数组）。"""
    a = list(a or [])
    b = list(b or [])
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.name != y.name or bool(x.visible) != bool(y.visible):
            return False
        if tuple(int(v) for v in x.local) != tuple(int(v) for v in y.local):
            return False
        mx, my = x.mask, y.mask
        if mx is None or my is None:
            if mx is not my:
                return False
        elif mx.shape != my.shape or not np.array_equal(mx, my):
            return False
    return True
