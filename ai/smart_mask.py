"""一键选区：天空 / 人物。

SAM 只认"点提示"，不认识"天空""人物"这些语义。所以这里做的是
"先找点、再交给 SAM 精确勾边"：

- 天空：用颜色启发式在画面上方找几个像天空的种子点，交给 SAM 分割。
- 人物：用 YOLO 检测出人的框，取框内点当正提示、框外点当负提示，
  交给 SAM 分割出贴合轮廓的蒙版。

依赖：torch / segment-anything / opencv（天空无需额外模型）；
人物首次使用需要 ultralytics，并会下载 yolov8n.pt（约 6MB）到 ai/models/。
"""

import os

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE, "ai", "models")
YOLO_WEIGHTS = os.path.join(MODELS_DIR, "yolov8n.pt")

_yolo = None


def _is_sky_like(rgb, x, y):
    """判断某像素是否像天空：偏蓝且不过暗，或明亮且低饱和（白云/阴天）。"""
    r, g, b = [int(v) for v in rgb[y, x]]
    bright = (r + g + b) / (3 * 255)
    mx = max(r, g, b)
    mn = min(r, g, b)
    sat = (mx - mn) / mx if mx else 0
    blue = (b - r) / 255
    return (blue > 0.03 and bright > 0.25) or (bright > 0.65 and sat < 0.25)


def sky_hint_points(rgb):
    """在画面上方按颜色采样若干天空种子点。

    返回 (points, found_sky)；points 为 [(x, y), ...]。
    找不到天空时返回画面顶部中点作为兜底，found_sky=False。
    """
    h, w = rgb.shape[:2]
    xs = [int(w * f) for f in (0.12, 0.32, 0.5, 0.68, 0.88)]
    for frac in (0.04, 0.10, 0.18, 0.28):
        y = max(0, min(h - 1, int(h * frac)))
        pts = [(x, y) for x in xs if _is_sky_like(rgb, x, y)]
        if len(pts) >= 2:
            return pts, True
    return [(w // 2, max(0, int(h * 0.05)))], False


def select_sky(segmenter, rgb):
    """用 SAM 分割天空，返回 (mask, score, note)。"""
    points, found = sky_hint_points(rgb)
    coords = np.array(points, dtype=np.float32)
    labels = np.ones(len(points), dtype=np.int32)
    masks, scores, _ = segmenter.predictor.predict(
        point_coords=coords, point_labels=labels, multimask_output=True
    )
    best = int(np.argmax(scores))
    note = "" if found else "没找到明显天空，用了画面顶部作为提示点"
    return masks[best].astype(np.float32), float(scores[best]), note


def _get_yolo():
    """懒加载 YOLO：首次调用才导入 ultralytics，避免拖慢启动。"""
    global _yolo
    if _yolo is None:
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError(
                "一键选人物需要 ultralytics。请在项目目录执行：\n"
                "uv pip install --python .venv/Scripts/python.exe ultralytics\n"
                f"原始错误：{e}"
            )
        os.makedirs(MODELS_DIR, exist_ok=True)
        _yolo = YOLO(YOLO_WEIGHTS)  # 权重不存在时 ultralytics 会自动下载
    return _yolo


def select_person(segmenter, rgb):
    """YOLO 检测人 + SAM 精修，返回 (mask, score, note)。

    没检测到人时返回 (None, 0, note)，由调用方给出提示。
    """
    yolo = _get_yolo()
    results = yolo(rgb, classes=[0], verbose=False)  # class 0 = person
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None, 0.0, "没检测到人，试试手动点选"

    # 取置信度最高的人
    best_i = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[best_i].cpu().numpy()]
    conf = float(boxes.conf[best_i].cpu().numpy())
    h, w = rgb.shape[:2]

    # 正提示：框内胸部位置 + 框中心，尽量落在人身上而不是背景
    pos = [
        ((x1 + x2) / 2, y1 + (y2 - y1) * 0.3),
        ((x1 + x2) / 2, y1 + (y2 - y1) * 0.6),
    ]
    # 负提示：四个角落，帮 SAM 把人从背景里剥离
    neg = [
        (w * 0.02, h * 0.02), (w * 0.98, h * 0.02),
        (w * 0.02, h * 0.98), (w * 0.98, h * 0.98),
    ]
    coords = np.array(pos + neg, dtype=np.float32)
    labels = np.array([1, 1, 0, 0, 0, 0], dtype=np.int32)
    masks, scores, _ = segmenter.predictor.predict(
        point_coords=coords, point_labels=labels, multimask_output=True
    )
    # 在候选里选与人框重叠最大的那个，避免 SAM 选到背景
    best = _pick_mask_in_box(masks, x1, y1, x2, y2)
    note = f"检测到 1 人（置信度 {conf:.2f}）"
    return masks[best].astype(np.float32), float(scores[best]), note


def _pick_mask_in_box(masks, x1, y1, x2, y2):
    """从 SAM 的多个候选蒙版里挑与人框重叠最大的一个。"""
    area = max(1.0, (x2 - x1) * (y2 - y1))
    best_i, best_score = 0, -1.0
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        inside = ((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).sum()
        # 用"框内占比"兼顾位置与大小
        score = inside / max(1, len(xs)) * (inside / area)
        if score > best_score:
            best_i, best_score = i, score
    return best_i
