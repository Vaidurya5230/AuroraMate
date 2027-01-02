"""放大检视（ROI）渲染辅助（engine 层）。

大图在界面里编辑时底图长边只有 1400 像素；放大到接近 1:1 时如果只拉伸
这张小图，细节会明显发虚。这里提供按「输出区域」做全分辨率渲染的辅助：

- apply_geometry_region: 只对原图的目标区域做镜头校正 + Upright 透视，
  结果与整图处理后裁剪一致；
- crop_mask_layers: 把预览尺寸的蒙版层按归一化坐标裁到同一区域并缩放到
  区域像素尺寸，供区域调色时做局部调整。
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .lens import apply_lens_correction_region, normalize_lens
from .upright import (
    apply_upright_region,
    has_transform,
    normalize_upright,
    source_box_for_output_box,
)


def _lens_active(lens) -> bool:
    profile = normalize_lens(lens)
    if profile is None:
        return False
    if profile["distortion_strength"] > 0 and any(
        abs(profile[k]) > 1e-6 for k in ("k1", "k2", "k3")
    ):
        return True
    return profile["vignette_strength"] > 0 and any(
        abs(profile[k]) > 1e-6 for k in ("v1", "v2", "v3")
    )


def apply_geometry_region(image, lens, upright, box, scale=1.0):
    """返回 image 经镜头校正 + Upright 后在 box 区域的裁剪。

    box=(x0,y0,x1,y1) 是「校正后全图」的像素坐标（右/下不含）；
    scale=1.0 时输出全分辨率区域 (x1-x0, y1-y0)，<1 时按比例缩小输出
    （供放大倍率不高时的视口渲染，像素总数与屏幕需求相当）。
    """
    width, height = image.size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("渲染区域为空")
    box = (x0, y0, x1, y1)
    scale = max(0.01, float(scale))
    out_w = max(1, int(round((x1 - x0) * scale)))
    out_h = max(1, int(round((y1 - y0) * scale)))

    p_up = normalize_upright(upright)
    up_active = p_up is not None and has_transform(p_up)
    lens_active = _lens_active(lens)

    if up_active:
        source_box = source_box_for_output_box(p_up, (width, height), box)
    else:
        source_box = box

    if lens_active:
        stage = apply_lens_correction_region(image, lens, source_box, scale=scale)
        stage_scale = scale
    else:
        stage = image.crop(source_box)
        stage_scale = 1.0

    if not up_active:
        if stage.size != (out_w, out_h):
            stage = stage.resize((out_w, out_h), Image.LANCZOS)
        return stage
    return apply_upright_region(
        stage, p_up, source_box[:2], box, (width, height),
        scale=scale, source_scale=stage_scale,
    )


def _crop_resize_mask(mask, norm_box, size):
    """把预览坐标系的浮点蒙版按归一化区域 norm_box=(nx0,ny0,nx1,ny1) 裁剪并缩放。"""
    mh, mw = mask.shape[:2]
    x0 = max(0, int(math.floor(norm_box[0] * mw)))
    y0 = max(0, int(math.floor(norm_box[1] * mh)))
    x1 = min(mw, int(math.ceil(norm_box[2] * mw)))
    y1 = min(mh, int(math.ceil(norm_box[3] * mh)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size[1], size[0]), dtype=np.float32)
    sub = np.clip(mask[y0:y1, x0:x1], 0.0, 1.0)
    m = Image.fromarray((sub * 255.0 + 0.5).astype(np.uint8), "L")
    if m.size != (int(size[0]), int(size[1])):
        m = m.resize((int(size[0]), int(size[1])), Image.BILINEAR)
    return np.asarray(m, dtype=np.float32) / 255.0


def crop_mask_layers(mask_layers, norm_box, size):
    """把多蒙版层裁到归一化区域并缩放到区域像素尺寸。"""
    out = []
    for layer_mask, local in mask_layers or ():
        if layer_mask is None:
            continue
        out.append((_crop_resize_mask(layer_mask, norm_box, size), local))
    return out
