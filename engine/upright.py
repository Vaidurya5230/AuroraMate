"""Upright 透视校正（engine 层）：类似 Lightroom Upright 的几何变换。

模型（各向同性归一化坐标：像素相对画面中心、除以 D = max(W, H) / 2）：

    H = R(旋转) · Kv(垂直透视) · Kh(水平透视)
    Kv(kv): (x, y) -> (x / (1 + kv·y), y / (1 + kv·y))     # 修汇聚竖线（梯形）
    Kh(kh): (x, y) -> (x / (1 + kh·x), y / (1 + kh·x))     # 修汇聚横线

输出按原尺寸（不裁尺寸），自动放大到画面内接矩形铺满（避免出现黑边），
再叠加用户的「缩放」。参数可进历史、配方，预览与导出共用同一份实现。

求解：
- 引导线 / 自动检测到的直线 → 高斯-牛顿最小二乘求 (旋转, kv, kh)，
  让竖直引导线变竖直（u1 = u2）、水平引导线变水平（v1 = v2）。
- 自动模式用 Sobel 边缘 + Hough 变换找画面里接近水平/竖直的长直线。
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

# 参数限幅
MAX_ROTATE = 25.0     # 度
MAX_KEYSTONE = 0.5    # 归一化坐标下的投影系数
KV_SLIDER_SPAN = 0.35  # 滑杆 ±100 对应的 kv/kh 大小
MIN_ZOOM, MAX_ZOOM = 50, 200
MAX_GUIDES = 4

DEFAULT_UPRIGHT = {"rotate": 0.0, "vertical": 0.0, "horizontal": 0.0, "zoom": 100, "guides": []}


def _clamp(value, low, high, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:
        return default
    return max(low, min(high, number))


def normalize_upright(value) -> dict | None:
    """整理透视校正参数；全为默认值且没有引导线时返回 None。"""
    if not isinstance(value, dict):
        return None
    rotate = round(_clamp(value.get("rotate", 0.0), -MAX_ROTATE, MAX_ROTATE), 4)
    vertical = round(_clamp(value.get("vertical", 0.0), -MAX_KEYSTONE, MAX_KEYSTONE), 5)
    horizontal = round(_clamp(value.get("horizontal", 0.0), -MAX_KEYSTONE, MAX_KEYSTONE), 5)
    zoom = int(round(_clamp(value.get("zoom", 100), MIN_ZOOM, MAX_ZOOM, 100)))
    guides = []
    raw_guides = value.get("guides")
    if isinstance(raw_guides, (list, tuple)):
        for item in raw_guides:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                continue
            coords = [_clamp(v, 0.0, 1.0, 0.0) for v in item]
            dx = abs(coords[2] - coords[0])
            dy = abs(coords[3] - coords[1])
            if dx < 0.005 and dy < 0.005:
                continue
            guides.append([round(v, 4) for v in coords])
            if len(guides) >= MAX_GUIDES:
                break
    is_identity = (abs(rotate) < 1e-6 and abs(vertical) < 1e-6
                   and abs(horizontal) < 1e-6 and zoom == 100)
    if is_identity and not guides:
        return None
    return {
        "rotate": rotate,
        "vertical": vertical,
        "horizontal": horizontal,
        "zoom": zoom,
        "guides": guides,
    }


def has_transform(params) -> bool:
    """是否有实际的几何变换（只看系数，忽略引导线）。"""
    p = normalize_upright(params)
    if p is None:
        return False
    return not (abs(p["rotate"]) < 1e-6 and abs(p["vertical"]) < 1e-6
                and abs(p["horizontal"]) < 1e-6 and p["zoom"] == 100)


# ---------- 单应矩阵与几何 ----------

def _rot_matrix(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _kv_matrix(kv: float) -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, kv, 1.0]], dtype=np.float64)


def _kh_matrix(kh: float) -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [kh, 0.0, 1.0]], dtype=np.float64)


def homography(rotate: float, kv: float, kh: float) -> np.ndarray:
    """源坐标 → 校正后坐标的单应矩阵（各向同性归一化坐标，未含自动缩放）。"""
    return _rot_matrix(rotate) @ _kv_matrix(kv) @ _kh_matrix(kh)


def project(H: np.ndarray, x: float, y: float):
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(w) < 1e-12:
        w = 1e-12 if w >= 0 else -1e-12
    return ((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w,
            (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w)


def _aspect_half(width: int, height: int):
    """返回 (半宽, 半高, 归一化长度)：各向同性归一化坐标里画面范围是 ±aw × ±ah。"""
    longest = float(max(width, height))
    d = longest / 2.0
    return width / longest, height / longest, d


def fit_zoom(rotate: float, kv: float, kh: float, width: int, height: int) -> float:
    """自动放大倍数 Z：把变换后的图像四边形缩放到刚好盖住整个输出画框。"""
    if abs(rotate) < 1e-9 and abs(kv) < 1e-9 and abs(kh) < 1e-9:
        return 1.0
    aw, ah, _d = _aspect_half(width, height)
    H = homography(rotate, kv, kh)
    corners = [project(H, sx * aw, sy * ah) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    quad = [corners[0], corners[1], corners[3], corners[2]]  # 顺序：左上 右上 右下 左下
    area = 0.0
    for i in range(4):
        x1, y1 = quad[i]
        x2, y2 = quad[(i + 1) % 4]
        area += x1 * y2 - x2 * y1
    orient = 1.0 if area >= 0 else -1.0

    def inside(px: float, py: float) -> bool:
        for i in range(4):
            x1, y1 = quad[i]
            x2, y2 = quad[(i + 1) % 4]
            cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
            if cross * orient < -1e-9:
                return False
        return True

    lo, hi = 0.0, 2.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ok = all(inside(sx * mid * aw, sy * mid * ah) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0))
        if ok:
            lo = mid
        else:
            hi = mid
    if lo <= 1e-6:
        return 1.0
    return 1.0 / lo


def _pixel_to_source_matrix(rotate: float, kv: float, kh: float, zoom_pct: float,
                            width: int, height: int) -> np.ndarray:
    """输出像素 (x, y) → 源像素 (u, v) 的 3×3 齐次矩阵。"""
    aw, ah, d = _aspect_half(width, height)
    z_fit = fit_zoom(rotate, kv, kh, width, height)
    z_total = z_fit * (zoom_pct / 100.0)
    Hinv = np.linalg.inv(homography(rotate, kv, kh))
    dmat = np.array([[1.0 / d, 0.0, -width / (2.0 * d)],
                     [0.0, 1.0 / d, -height / (2.0 * d)],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    scale = np.diag([1.0 / z_total, 1.0 / z_total, 1.0])
    smat = np.array([[d, 0.0, width / 2.0],
                     [0.0, d, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)
    return smat @ Hinv @ scale @ dmat


def _pil_coeffs(matrix: np.ndarray):
    denom = matrix[2, 2]
    if abs(denom) < 1e-12:
        denom = 1e-12
    m = matrix / denom
    return (float(m[0, 0]), float(m[0, 1]), float(m[0, 2]),
            float(m[1, 0]), float(m[1, 1]), float(m[1, 2]),
            float(m[2, 0]), float(m[2, 1]))


def apply_upright(image: Image.Image, params) -> Image.Image:
    """对 PIL 图像做透视校正（输出尺寸不变）；无有效变换时返回副本。"""
    p = normalize_upright(params)
    if p is None or not has_transform(p):
        return image.copy()
    width, height = image.size
    if width <= 1 or height <= 1:
        return image.copy()
    matrix = _pixel_to_source_matrix(
        p["rotate"], p["vertical"], p["horizontal"], p["zoom"], width, height
    )
    coeffs = _pil_coeffs(matrix)
    return image.transform(
        image.size, Image.Transform.PERSPECTIVE, coeffs,
        resample=Image.Resampling.BICUBIC,
    )


# ---------- 引导线坐标换算（画布叠加与原图坐标互转） ----------

def source_to_output_point(params, x01: float, y01: float, width: int, height: int):
    """原图归一化坐标 (0~1) → 校正后显示图归一化坐标 (0~1)。"""
    p = normalize_upright(params)
    if p is None:
        return (x01, y01)
    _aw, _ah, d = _aspect_half(width, height)
    sx = (x01 - 0.5) * width / d
    sy = (y01 - 0.5) * height / d
    H = homography(p["rotate"], p["vertical"], p["horizontal"])
    dx, dy = project(H, sx, sy)
    z = fit_zoom(p["rotate"], p["vertical"], p["horizontal"], width, height) * (p["zoom"] / 100.0)
    ox = dx * z
    oy = dy * z
    return ((ox * d) / width + 0.5, (oy * d) / height + 0.5)


def output_to_source_point(params, ox01: float, oy01: float, width: int, height: int):
    """校正后显示图归一化坐标 (0~1) → 原图归一化坐标 (0~1)。"""
    p = normalize_upright(params)
    if p is None:
        return (ox01, oy01)
    _aw, _ah, d = _aspect_half(width, height)
    ox = (ox01 - 0.5) * width / d
    oy = (oy01 - 0.5) * height / d
    z = fit_zoom(p["rotate"], p["vertical"], p["horizontal"], width, height) * (p["zoom"] / 100.0)
    dx, dy = ox / z, oy / z
    Hinv = np.linalg.inv(homography(p["rotate"], p["vertical"], p["horizontal"]))
    sx, sy = project(Hinv, dx, dy)
    return ((sx * d) / width + 0.5, (sy * d) / height + 0.5)


# ---------- 由直线求参数 ----------

def _norm_points(size, x01, y01):
    width, height = size
    _aw, _ah, d = _aspect_half(width, height)
    return ((x01 - 0.5) * width / d, (y01 - 0.5) * height / d)


def _map_points(rotate, kv, kh, p1, p2):
    H = homography(rotate, kv, kh)
    return project(H, p1[0], p1[1]) + project(H, p2[0], p2[1])


def _solve_params(vertical_lines, horizontal_lines, active, size, max_iter=30):
    """高斯-牛顿求解 (rotate_rad, kv, kh)，让竖直/水平引导线分别变竖直/水平。

    vertical_lines / horizontal_lines: [(p1_norm, p2_norm, weight), ...]
    active: 长度 3 的布尔序列，对应 [rotate, kv, kh] 是否参与求解。
    """
    params = np.zeros(3, dtype=np.float64)  # [rotate_rad, kv, kh]
    active_idx = [i for i, flag in enumerate(active) if flag]
    if not active_idx:
        return 0.0, 0.0, 0.0

    def residuals(p):
        rot = math.degrees(p[0])
        res = []
        for item in vertical_lines:
            p1, p2, w = item[0], item[1], item[2]
            u1, _v1, u2, _v2 = _map_points(rot, p[1], p[2], p1, p2)
            length = max(1e-6, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            res.append(w * (u1 - u2) / length)
        for item in horizontal_lines:
            p1, p2, w = item[0], item[1], item[2]
            _u1, v1, _u2, v2 = _map_points(rot, p[1], p[2], p1, p2)
            length = max(1e-6, math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            res.append(w * (v1 - v2) / length)
        # 极弱的先验：让没有约束的参数留在 0，并抑制病态解
        for i in active_idx:
            res.append(0.02 * p[i])
        return np.asarray(res, dtype=np.float64)

    for _ in range(max_iter):
        r = residuals(params)
        jac = np.zeros((len(r), len(active_idx)), dtype=np.float64)
        eps = 1e-4
        for col, idx in enumerate(active_idx):
            step = np.zeros(3)
            step[idx] = eps
            jac[:, col] = (residuals(params + step) - residuals(params - step)) / (2 * eps)
        # Levenberg-Marquardt 小阻尼，保证稳定
        jtj = jac.T @ jac + 1e-8 * np.eye(len(active_idx))
        try:
            delta = np.linalg.solve(jtj, -jac.T @ r)
        except np.linalg.LinAlgError:
            break
        for col, idx in enumerate(active_idx):
            params[idx] += float(delta[col])
        # 限幅
        params[0] = max(-math.radians(MAX_ROTATE), min(math.radians(MAX_ROTATE), params[0]))
        params[1] = max(-MAX_KEYSTONE, min(MAX_KEYSTONE, params[1]))
        params[2] = max(-MAX_KEYSTONE, min(MAX_KEYSTONE, params[2]))
        if float(np.max(np.abs(delta))) < 1e-8:
            break
    return math.degrees(params[0]), float(params[1]), float(params[2])


def _split_lines_by_type(lines, size):
    """把 [(x1,y1,x2,y2,weight), ...] (0~1 坐标) 按倾斜方向分成竖直线/水平线。"""
    width, height = size
    vertical, horizontal = [], []
    for item in lines:
        x1, y1, x2, y2 = item[0], item[1], item[2], item[3]
        weight = float(item[4]) if len(item) > 4 else 1.0
        dx = abs(x2 - x1) * width
        dy = abs(y2 - y1) * height
        if dx < 2.0 and dy < 2.0:
            continue
        p1 = _norm_points(size, x1, y1)
        p2 = _norm_points(size, x2, y2)
        if dy >= dx:
            vertical.append((p1, p2, weight, dx / max(1e-6, dy)))
        else:
            horizontal.append((p1, p2, weight, dy / max(1e-6, dx)))
    return vertical, horizontal


def _angle_spread(lines_norm):
    angles = []
    for p1, p2, *_ in lines_norm:
        angles.append(math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])))
    if len(angles) < 2:
        return 0.0
    ref = angles[0]
    diffs = [((a - ref + 90.0) % 180.0) - 90.0 for a in angles]
    return max(diffs) - min(diffs)


def solve_upright(vertical_guides, horizontal_guides, mode, size):
    """根据竖直线 / 水平线求解 (rotate 度, kv, kh)。

    vertical_guides / horizontal_guides: [(x1,y1,x2,y2,weight), ...]，0~1 坐标。
    mode: level / vertical / full / guided / auto。
    """
    vertical, _ = _split_lines_by_type(
        [(v[0], v[1], v[2], v[3], v[4] if len(v) > 4 else 1.0) for v in vertical_guides], size
    )
    _, horizontal = _split_lines_by_type(
        [(h[0], h[1], h[2], h[3], h[4] if len(h) > 4 else 1.0) for h in horizontal_guides], size
    )
    if mode == "level":
        # 有水平线时只用水平线定水平（竖直透视不会让水平线倾斜，混入竖直线会把梯形误当倾斜）
        if horizontal:
            return _solve_params([], horizontal, (True, False, False), size)
        if vertical:
            return _solve_params(vertical, [], (True, False, False), size)
        return 0.0, 0.0, 0.0
    if mode == "vertical":
        if not vertical:
            return 0.0, 0.0, 0.0
        return _solve_params(vertical, [], (False, True, False), size)
    if mode == "auto":
        if vertical and horizontal:
            return _solve_params(vertical, horizontal, (True, True, True), size)
        if vertical:
            return _solve_params(vertical, [], (True, True, False), size)
        if horizontal:
            if len(horizontal) >= 2 and _angle_spread(horizontal) > 1.5:
                return _solve_params([], horizontal, (True, False, True), size)
            return _solve_params([], horizontal, (True, False, False), size)
        return 0.0, 0.0, 0.0
    if mode == "full":
        if not vertical and not horizontal:
            return 0.0, 0.0, 0.0
        if not vertical:
            return _solve_params([], horizontal, (True, False, True), size)
        if not horizontal:
            return _solve_params(vertical, [], (True, True, False), size)
        return _solve_params(vertical, horizontal, (True, True, True), size)
    # guided：按引导线组合决定自由度
    if vertical and horizontal:
        return _solve_params(vertical, horizontal, (True, True, True), size)
    if vertical:
        if len(vertical) >= 2:
            return _solve_params(vertical, [], (True, True, False), size)
        return _solve_params(vertical, [], (True, False, False), size)
    if horizontal:
        if len(horizontal) >= 2 and _angle_spread(horizontal) > 1.5:
            return _solve_params([], horizontal, (True, False, True), size)
        return _solve_params([], horizontal, (True, False, False), size)
    return 0.0, 0.0, 0.0


def solve_from_guides(guides_01, size, zoom=100):
    """由用户画的引导线（0~1 坐标 [x0,y0,x1,y1]）求完整 upright 参数字典。"""
    vertical, horizontal = [], []
    width, height = size
    for x0, y0, x1, y1 in guides_01 or []:
        dx = abs(x1 - x0) * width
        dy = abs(y1 - y0) * height
        if dy >= dx:
            vertical.append((x0, y0, x1, y1, 1.0))
        else:
            horizontal.append((x0, y0, x1, y1, 1.0))
    rotate, kv, kh = solve_upright(vertical, horizontal, "guided", size)
    return normalize_upright({
        "rotate": rotate, "vertical": kv, "horizontal": kh,
        "zoom": zoom, "guides": [list(g) for g in (guides_01 or [])],
    })


# ---------- 自动检测直线 ----------

def _hough_peaks(mag, gx, gy, near_vertical: bool, max_lines: int = 6,
                 angle_limit_deg: float = 22.0, theta_step: float = 0.75):
    """在边缘梯度图上用 Hough 变换找接近竖直（或水平）的直线。

    返回 [(phi_deg, rho_px, votes), ...]（phi 为法线角：竖直线 phi≈0，水平线 phi≈90）。
    """
    h, w = mag.shape
    ys, xs = np.nonzero(mag > 0)
    if len(xs) < 30:
        return []
    # 边缘方向 = 梯度方向的垂直方向；按梯度主方向筛选候选边缘点
    gxv = gx[ys, xs]
    gyv = gy[ys, xs]
    if near_vertical:
        # 近竖直边缘 → 梯度主要沿 x 方向
        keep = np.abs(gxv) >= np.abs(gyv) * 0.75
        center = 0.0
    else:
        keep = np.abs(gyv) >= np.abs(gxv) * 0.75
        center = math.pi / 2.0
    xs = xs[keep].astype(np.float64)
    ys = ys[keep].astype(np.float64)
    if len(xs) < 30:
        return []
    # 最多抽样 60000 个点，控制耗时
    if len(xs) > 60000:
        pick = np.linspace(0, len(xs) - 1, 60000).astype(np.int64)
        xs, ys = xs[pick], ys[pick]

    step = math.radians(theta_step)
    limit = math.radians(angle_limit_deg)
    phis = np.arange(center - limit, center + limit + step * 0.5, step)
    diag = math.hypot(w, h)
    n_rho = int(math.ceil(diag)) * 2 + 3
    rho_offset = int(math.ceil(diag)) + 1
    acc = np.zeros((len(phis), n_rho), dtype=np.float32)
    for i, phi in enumerate(phis):
        cos_p, sin_p = math.cos(phi), math.sin(phi)
        rho = xs * cos_p + ys * sin_p
        idx = np.rint(rho).astype(np.int32) + rho_offset
        valid = (idx >= 0) & (idx < n_rho)
        acc[i] = np.bincount(idx[valid], minlength=n_rho)[:n_rho]

    # 峰值提取 + 非极大值抑制（角度邻域 ±2 格、rho 邻域 ±5px）
    peaks = []
    work = acc.copy()
    min_votes = max(22, int(0.10 * float(acc.max())))
    for _ in range(max_lines * 2):
        flat_idx = int(np.argmax(work))
        ti, ri = divmod(flat_idx, n_rho)
        votes = float(work[ti, ri])
        if votes < min_votes:
            break
        phi_deg = math.degrees(float(phis[ti]))
        rho_px = float(ri - rho_offset)
        is_dup = any(
            abs(phi_deg - p[0]) < 1.8 and abs(rho_px - p[1]) < 12.0 for p in peaks
        )
        if not is_dup:
            peaks.append((phi_deg, rho_px, votes))
        t0, t1 = max(0, ti - 2), min(len(phis), ti + 3)
        r0, r1 = max(0, ri - 5), min(n_rho, ri + 6)
        work[t0:t1, r0:r1] = 0.0
        if len(peaks) >= max_lines:
            break
    return peaks


def _refine_hough_line(ex, ey, emag, phi_deg, rho, near_vertical, gw, gh):
    """用靠近 Hough 直线的边缘像素做加权最小二乘，精修直线位置与斜率。"""
    phi = math.radians(phi_deg)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    dist = ex * cos_p + ey * sin_p - rho
    near = np.abs(dist) <= 2.2
    if np.count_nonzero(near) < 12:
        return None
    px = ex[near].astype(np.float64)
    py = ey[near].astype(np.float64)
    w = emag[near].astype(np.float64) + 1e-3
    if near_vertical:
        # x = a + b*y
        sw = w.sum()
        sy = (w * py).sum() / sw
        sx = (w * px).sum() / sw
        var_y = (w * (py - sy) ** 2).sum()
        if var_y < 1e-6:
            return None
        cov = (w * (py - sy) * (px - sx)).sum()
        b = cov / var_y
        a = sx - b * sy
        x0, x1 = a, a + b * (gh - 1)
        return ((x0, 0.0), (x1, float(gh - 1)), float(sw))
    # y = a + b*x
    sw = w.sum()
    sx = (w * px).sum() / sw
    sy = (w * py).sum() / sw
    var_x = (w * (px - sx) ** 2).sum()
    if var_x < 1e-6:
        return None
    cov = (w * (px - sx) * (py - sy)).sum()
    b = cov / var_x
    a = sy - b * sx
    y0, y1 = a, a + b * (gw - 1)
    return ((0.0, y0), (float(gw - 1), y1), float(sw))


def detect_lines(image: Image.Image, max_lines: int = 5):
    """检测画面里接近水平/竖直的长直线。

    返回 {"vertical": [(x1,y1,x2,y2,weight)...], "horizontal": [...]}，坐标 0~1。
    """
    gray = image.convert("L")
    width, height = gray.size
    scale = min(1.0, 640.0 / max(width, height))
    if scale < 1.0:
        gray = gray.resize((max(8, int(width * scale)), max(8, int(height * scale))),
                           Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    h, w = arr.shape
    if h < 16 or w < 16:
        return {"vertical": [], "horizontal": []}
    # Sobel
    gx = np.zeros_like(arr)
    gy = np.zeros_like(arr)
    gx[:, 1:-1] = (arr[:, 2:] - arr[:, :-2]) * 0.5
    gy[1:-1, :] = (arr[2:, :] - arr[:-2, :]) * 0.5
    mag = np.hypot(gx, gy)
    # 去掉最外圈 2px 的边框伪边缘
    mag[:2, :] = 0.0
    mag[-2:, :] = 0.0
    mag[:, :2] = 0.0
    mag[:, -2:] = 0.0
    thresh = max(float(np.percentile(mag, 88.0)), 0.02)
    edges = np.where(mag >= thresh, mag, 0.0)
    ey_all, ex_all = np.nonzero(edges > 0)
    emag_all = edges[ey_all, ex_all]

    result = {"vertical": [], "horizontal": []}
    for near_vertical, key in ((True, "vertical"), (False, "horizontal")):
        peaks = _hough_peaks(edges, gx, gy, near_vertical, max_lines=max_lines)
        max_votes = max([p[2] for p in peaks], default=1.0)
        for phi_deg, rho_px, votes in peaks:
            refined = _refine_hough_line(
                ex_all, ey_all, emag_all, phi_deg, rho_px, near_vertical, w, h
            )
            if refined is None:
                continue
            (xa, ya), (xb, yb), support = refined
            if near_vertical:
                if max(abs(xa), abs(xb)) > w * 1.15:
                    continue
            else:
                if max(abs(ya), abs(yb)) > h * 1.15:
                    continue
            result[key].append((
                xa / max(1, w - 1), ya / max(1, h - 1),
                xb / max(1, w - 1), yb / max(1, h - 1),
                votes / max(1.0, max_votes),
            ))
        result[key].sort(key=lambda item: -item[4])
    return result


def estimate_upright(image: Image.Image, mode: str) -> dict | None:
    """自动估计透视参数。mode: auto / level / vertical / full。"""
    lines = detect_lines(image)
    vertical = lines.get("vertical") or []
    horizontal = lines.get("horizontal") or []
    size = image.size
    rotate, kv, kh = solve_upright(vertical, horizontal, mode, size)
    # 自动检测有噪声：限幅避免离谱结果
    if mode in ("auto", "level", "full"):
        rotate = max(-8.0, min(8.0, rotate))
    if mode == "auto":
        kv = max(-0.22, min(0.22, kv))
        kh = max(-0.18, min(0.18, kh))
    params = normalize_upright({"rotate": rotate, "vertical": kv, "horizontal": kh, "zoom": 100})
    if params is None:
        return None
    return params


# ---------- 局部区域渲染（放大检视用） ----------

def _pixel_matrix_for(params, full_size):
    p = normalize_upright(params)
    if p is None or not has_transform(p):
        return None
    width, height = int(full_size[0]), int(full_size[1])
    if width <= 1 or height <= 1:
        return None
    return _pixel_to_source_matrix(
        p["rotate"], p["vertical"], p["horizontal"], p["zoom"], width, height
    )


def _apply_matrix_points(matrix, points):
    result = []
    for x, y in points:
        w = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
        if abs(w) < 1e-12:
            w = 1e-12 if w >= 0 else -1e-12
        result.append((
            (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / w,
            (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / w,
        ))
    return result


def source_box_for_output_box(params, full_size, box, margin=4):
    """输出区域 box=(x0,y0,x1,y1)（全图像素，右/下不含）需要从源图读取的包围盒。"""
    width, height = int(full_size[0]), int(full_size[1])
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    matrix = _pixel_matrix_for(params, (width, height))
    if matrix is None or x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)
    pts = _apply_matrix_points(matrix, [
        (x0, y0), (max(x0, x1 - 1), y0), (x0, max(y0, y1 - 1)),
        (max(x0, x1 - 1), max(y0, y1 - 1)),
    ])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bx0 = max(0, int(math.floor(min(xs))) - margin)
    bx1 = min(width, int(math.ceil(max(xs))) + 1 + margin)
    by0 = max(0, int(math.floor(min(ys))) - margin)
    by1 = min(height, int(math.ceil(max(ys))) + 1 + margin)
    return (bx0, by0, bx1, by1)


def apply_upright_region(source_crop, params, crop_origin, out_box, full_size,
                         scale=1.0, source_scale=1.0):
    """对已经裁剪好的源图区域做透视校正，只输出 out_box 对应的像素。

    source_crop: 源图在 crop_origin=(bx0,by0) 处的裁剪（一般由
        source_box_for_output_box 算出）；source_scale 表示该裁剪相对
        源图全分辨率的缩放（<1 时为已缩小过的裁剪）。
    out_box: 需要的输出区域 (x0,y0,x1,y1)，全图像素坐标。
    full_size: 整张图尺寸，坐标换算与自动缩放都按整图计算。
    scale: 输出缩放比例（1.0 = 全分辨率）。
    """
    width, height = int(full_size[0]), int(full_size[1])
    x0, y0, x1, y1 = (int(v) for v in out_box)
    scale = max(0.01, float(scale))
    source_scale = max(0.01, float(source_scale))
    out_w = max(1, int(round((x1 - x0) * scale)))
    out_h = max(1, int(round((y1 - y0) * scale)))
    matrix = _pixel_matrix_for(params, (width, height))
    if matrix is None:
        crop = source_crop.copy()
        if crop.size != (out_w, out_h):
            crop = crop.resize((out_w, out_h), Image.LANCZOS)
        return crop
    bx0, by0 = int(crop_origin[0]), int(crop_origin[1])
    # 输出像素 (u,v) → 全图输出坐标 (x0 + u/scale, y0 + v/scale)
    to_full_output = np.array([[1.0 / scale, 0.0, float(x0)],
                               [0.0, 1.0 / scale, float(y0)],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
    # 源图全分辨率坐标 → 已缩放裁剪图的像素坐标
    to_crop = np.array([[source_scale, 0.0, -float(bx0) * source_scale],
                        [0.0, source_scale, -float(by0) * source_scale],
                        [0.0, 0.0, 1.0]], dtype=np.float64)
    local = to_crop @ matrix @ to_full_output
    coeffs = _pil_coeffs(local)
    return source_crop.transform(
        (out_w, out_h), Image.Transform.PERSPECTIVE, coeffs,
        resample=Image.Resampling.BICUBIC,
    )
