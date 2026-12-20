"""SAM 主体识别引擎（ai 层，实验阶段）。

提供两种能力：
1. 点提示选区：给一个像素坐标，SAM 返回该点所在物体的蒙版（点树选树）。
2. 整图自动分割：自动找出图中所有物体（后续做天空/人物预设的基础）。

依赖：torch / torchvision / opencv-python-headless / segment-anything
模型权重放在 ai/models/ 下。
"""

import os

import numpy as np

# 模型根目录
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE, "ai", "models")

# 模型类型 -> 权重文件名（必须与 sam_model_registry 的 key 对应）
MODEL_FILES = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}


class Segmenter:
    """封装 SAM，加载一次模型后可反复对不同图片做点提示分割。"""

    def __init__(self, model_type="vit_b", device=None):
        import torch
        from segment_anything import sam_model_registry, SamPredictor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = os.path.join(MODELS_DIR, MODEL_FILES[model_type])
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"找不到模型权重：{ckpt}\n请先下载 SAM {model_type} 权重放到 ai/models/ 目录。"
            )

        sam = sam_model_registry[model_type](checkpoint=ckpt)
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)
        self._image_set = False

    def set_image(self, rgb_array):
        """设置当前图片。rgb_array 是 (H, W, 3) 的 RGB numpy 数组。"""
        self.predictor.set_image(rgb_array)
        self._image_set = True

    def click(self, x, y, positive=True, prev_mask=None):
        """点提示分割：返回该点所在物体的蒙版 (H, W) 的 float32 数组（0~1）。

        x, y 是图片像素坐标；positive=True 表示"选中这里"，False 表示"排除这里"。
        prev_mask 可传入上一次的蒙版，用于多点精修。
        """
        if not self._image_set:
            raise RuntimeError("请先调用 set_image() 设置图片。")
        point_coords = np.array([[x, y]], dtype=np.float32)
        point_labels = np.array([1 if positive else 0], dtype=np.int32)
        mask_input = None
        if prev_mask is not None:
            # SAM 要求 mask 输入是 (1, H, W) 的 float32 logits
            mask_input = prev_mask[None, :, :].astype(np.float32)

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            mask_input=mask_input,
            multimask_output=prev_mask is None,  # 首次给 3 个候选，精修时只给 1 个
        )
        # 取得分最高的蒙版
        best = int(np.argmax(scores))
        return masks[best].astype(np.float32), float(scores[best])

    def click_multi(self, points):
        """多点提示：points 是 [(x, y, label), ...]，label=1 选中 / 0 排除。"""
        if not self._image_set:
            raise RuntimeError("请先调用 set_image() 设置图片。")
        coords = np.array([[p[0], p[1]] for p in points], dtype=np.float32)
        labels = np.array([p[2] for p in points], dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=coords, point_labels=labels, multimask_output=True
        )
        best = int(np.argmax(scores))
        return masks[best].astype(np.float32), float(scores[best])
