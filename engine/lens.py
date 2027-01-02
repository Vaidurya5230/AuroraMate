"""镜头校正（engine 层）：导入 Adobe .lcp / lensfun .xml 镜头配置文件。

支持内容：
- 径向畸变（桶形 / 枕形）：r_src = r_out * (1 + k1*r^2 + k2*r^4 + k3*r^6)，
  按 Adobe LCP 约定，r 以焦距像素（由焦距 mm、裁切系数与图像宽度推算）归一化；
  缺少焦距信息时退化为按半对角线归一化（画面角点 r=1）。
- 暗角校正：gain = 1 / (1 + v1*r^2 + v2*r^4 + v3*r^6)，只提亮边缘、中心不变。
- 校正强度可分别按百分比 (0~100) 调整，结果可进历史、配方和导出。
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

MAX_NAME_LEN = 120
MAX_VIGNETTE_GAIN = 2.0  # 暗角校正最大提亮倍数
COEFF_LIMIT = 2.0
# lensfun 的暗角 pa 系数常到 -2~-4（如广角全开光圈），限幅放宽一些
VIG_COEFF_LIMIT = 4.0
DEFAULT_STRENGTH = 100


def _local(name: str) -> str:
    """把 {namespace}tag 或 prefix:attr 归一成小写本地名。"""
    return name.rsplit("}", 1)[-1].split(":")[-1].lower()


def _to_float(value, default=0.0) -> float:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _clamp(value, low, high, default=0.0) -> float:
    number = _to_float(value, default)
    return max(low, min(high, number))


def normalize_lens(value) -> dict | None:
    """把镜头配置参数字典整理为合法形式；没有任何有效系数时返回 None。"""
    if not isinstance(value, dict):
        return None
    try:
        k1 = round(_clamp(value.get("k1", 0.0), -COEFF_LIMIT, COEFF_LIMIT), 6)
        k2 = round(_clamp(value.get("k2", 0.0), -COEFF_LIMIT, COEFF_LIMIT), 6)
        k3 = round(_clamp(value.get("k3", 0.0), -COEFF_LIMIT, COEFF_LIMIT), 6)
        v1 = round(_clamp(value.get("v1", 0.0), -VIG_COEFF_LIMIT, VIG_COEFF_LIMIT), 6)
        v2 = round(_clamp(value.get("v2", 0.0), -VIG_COEFF_LIMIT, VIG_COEFF_LIMIT), 6)
        v3 = round(_clamp(value.get("v3", 0.0), -VIG_COEFF_LIMIT, VIG_COEFF_LIMIT), 6)
    except Exception:
        return None
    if not any(abs(c) > 1e-6 for c in (k1, k2, k3, v1, v2, v3)):
        return None
    focal = round(_clamp(value.get("focal_length", 0.0), 0.0, 5000.0), 3)
    raw_crop = _to_float(value.get("crop_factor", 1.0), 1.0)
    crop = 1.0 if raw_crop <= 0 else round(min(10.0, max(0.1, raw_crop)), 3)
    d_strength = int(round(_clamp(
        value.get("distortion_strength", DEFAULT_STRENGTH), 0, 100, DEFAULT_STRENGTH
    )))
    v_strength = int(round(_clamp(
        value.get("vignette_strength", DEFAULT_STRENGTH), 0, 100, DEFAULT_STRENGTH
    )))
    name = str(value.get("name", "") or "").strip()[:MAX_NAME_LEN]
    lens = str(value.get("lens", "") or "").strip()[:MAX_NAME_LEN]
    camera = str(value.get("camera", "") or "").strip()[:MAX_NAME_LEN]
    return {
        "name": name or lens or "镜头配置文件",
        "lens": lens,
        "camera": camera,
        "k1": k1, "k2": k2, "k3": k3,
        "v1": v1, "v2": v2, "v3": v3,
        "focal_length": focal,
        "crop_factor": crop,
        "distortion_strength": d_strength,
        "vignette_strength": v_strength,
    }


# ---------- 配置文件解析 ----------

_ATTR_RE = re.compile(r"""([A-Za-z_][\w:.\-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def _scan_text_attrs(text: str, add, depth=0) -> None:
    """用正则从一段 XML 文本里提取属性（可递归处理属性值里的嵌套 XML 字符串）。"""
    if depth > 6:
        return
    for match in _ATTR_RE.finditer(text):
        value = match.group(2)
        if value is None:
            value = match.group(3) or ""
        add(match.group(1), value)
        if value.strip().startswith("<"):
            _scan_text_attrs(html.unescape(value), add, depth + 1)


def _collect_attrs(text: str) -> dict[str, list[str]]:
    """从 XML 文本里收集全部属性（本地名小写 → 值列表），兼容嵌套 XML 字符串。"""
    attrs: dict[str, list[str]] = {}

    def add(name: str, value: str):
        attrs.setdefault(_local(name), []).append(value)

    def walk(elem, depth=0):
        if depth > 6:
            return
        for key, val in elem.attrib.items():
            val = str(val)
            add(key, val)
            if val.strip().startswith("<"):
                # 属性值里嵌的 XML 可能使用未在当前根节点声明的命名空间前缀，
                # 直接用正则扫描属性，避免 ElementTree 报 unbound prefix
                _scan_text_attrs(html.unescape(val), add, depth + 1)
        for child in elem:
            walk(child, depth + 1)

    try:
        root = ET.fromstring(text)
        walk(root)
    except ET.ParseError:
        pass
    if not attrs:
        # XML 解析失败时退回属性正则扫描（先反转义 &quot; 等）
        _scan_text_attrs(html.unescape(text), add)
    return attrs


def _first_num(attrs: dict[str, list[str]], names, default=0.0) -> float:
    for name in names:
        for raw in attrs.get(name.lower(), []):
            value = _to_float(raw, None)
            if value is not None:
                return value
    return default


def _first_str(attrs: dict[str, list[str]], names) -> str:
    for name in names:
        for raw in attrs.get(name.lower(), []):
            text = html.unescape(str(raw)).strip()
            if text and not text.startswith("<"):
                return text
    return ""


class LensSelectionRequired(ValueError):
    """lensfun 数据库文件里有多支镜头，需要调用方指定要导入哪一支。"""

    def __init__(self, names):
        self.names = list(names)
        super().__init__(f"文件包含 {len(self.names)} 支镜头，请选择要导入的一支")


def _lensfun_entry(elem) -> dict:
    """把 lensfun 的 <lens>（或裸的 distortion/vignetting 片段）整理成中间结构。"""
    model = ""
    maker = ""
    crop = 0.0
    for child in elem:
        tag = _local(child.tag)
        if tag == "model" and not model:
            model = (child.text or "").strip()
        elif tag == "maker" and not maker:
            maker = (child.text or "").strip()
        elif tag == "cropfactor":
            crop = _to_float(child.text, 0.0)
    distortions, vignettes = [], []
    for node in elem.iter():
        tag = _local(node.tag)
        if tag == "distortion":
            distortions.append({_local(k): str(v).strip() for k, v in node.attrib.items()})
        elif tag == "vignetting":
            vignettes.append({_local(k): str(v).strip() for k, v in node.attrib.items()})
    return {
        "model": model, "maker": maker, "crop": crop,
        "distortion": distortions, "vignetting": vignettes,
    }


def _lensfun_distortion_scale(params: dict):
    """返回 lensfun 畸变条目的缩放函数 r -> rd/ru（r 以画面角点为 1）；不支持的模型返回 None。"""
    model = str(params.get("model", "")).strip().lower()
    try:
        if model == "ptlens":
            # lensfun: Rd = Ru * (a*Ru^3 + b*Ru^2 + c*Ru + 1)
            a = float(params.get("a", 0.0))
            b = float(params.get("b", 0.0))
            c = float(params.get("c", 0.0))
            return lambda r: 1.0 + r * (c + r * (b + r * a))
        if model in ("poly3", "poly5"):
            k1 = float(params.get("k1", 0.0))
            if model == "poly3" and "k2" not in params and "k3" not in params:
                # lensfun 标准 poly3：Rd = Ru * (1 + k1*Ru^2)
                return lambda r: 1.0 + k1 * r * r
            k2 = float(params.get("k2", 0.0))
            k3 = float(params.get("k3", 0.0))
            return lambda r: 1.0 + r * r * (k1 + r * r * (k2 + r * r * k3))
        if any(k in params for k in ("k1", "k2", "k3")):
            # 也兼容直接写 k1/k2/k3 的简化 XML 条目
            k1 = float(params.get("k1", 0.0))
            k2 = float(params.get("k2", 0.0))
            k3 = float(params.get("k3", 0.0))
            return lambda r: 1.0 + r * r * (k1 + r * r * (k2 + r * r * k3))
    except (TypeError, ValueError):
        return None
    return None


def _fit_distortion_coeffs(scale_fn):
    """把任意径向模型最小二乘拟合成 k1/k2/k3（r 以半对角线/角点为 1）。"""
    radii = np.linspace(0.0, 1.0, 65)[1:]
    x2 = np.asarray(radii * radii, dtype=np.float64)
    target = np.array([scale_fn(float(r)) - 1.0 for r in radii], dtype=np.float64)
    basis = np.stack([x2, x2 * x2, x2 * x2 * x2], axis=1)
    coeffs, *_ = np.linalg.lstsq(basis, target, rcond=None)
    return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])


def _choose_lensfun_distortion(entry: dict, focal: float):
    candidates = []
    for params in entry["distortion"]:
        scale = _lensfun_distortion_scale(params)
        if scale is None:
            continue
        if not any(abs(scale(float(r)) - 1.0) > 1e-6 for r in (0.25, 0.5, 0.75, 1.0)):
            continue
        candidates.append((params, scale))
    if not candidates:
        return None
    if focal and focal > 0:
        with_focal = [(p, s) for p, s in candidates if _to_float(p.get("focal"), 0.0) > 0]
        if with_focal:
            return min(with_focal, key=lambda ps: abs(_to_float(ps[0].get("focal"), 0.0) - focal))
    if len(candidates) == 1:
        return candidates[0]
    # 没给焦距：取畸变最强的一档（通常是最广角端，变形最明显）
    return max(candidates, key=lambda ps: abs(ps[1](1.0) - 1.0))


def _choose_lensfun_vignette(entry: dict, focal: float, aperture: float = 0.0):
    """挑暗角标定档：优先同光圈（有拍摄光圈时），否则取最大光圈（暗角最重）。

    同焦距下镜头在最大光圈时暗角最明显、收小光圈后明显减轻；按 EXIF 光圈选档
    可以避免收光圈拍的片子被按全开光圈过校正。
    """
    candidates = []
    for params in entry["vignetting"]:
        terms = tuple(_to_float(params.get(k), 0.0) for k in ("k1", "k2", "k3"))
        if any(abs(t) > 1e-6 for t in terms):
            candidates.append((params, terms))
    if not candidates:
        return None
    pool = candidates
    if focal and focal > 0:
        with_focal = [c for c in candidates if _to_float(c[0].get("focal"), 0.0) > 0]
        if with_focal:
            best = min(abs(_to_float(c[0].get("focal"), 0.0) - focal) for c in with_focal)
            pool = [c for c in with_focal
                    if abs(abs(_to_float(c[0].get("focal"), 0.0) - focal) - best) <= 1e-6]
    positive = [c for c in pool if _to_float(c[0].get("aperture"), 0.0) > 0]
    if positive:
        if aperture and aperture > 0:
            # 取与拍摄光圈最接近的一档（如 f/6.3 拍的就用 f/6.3 的标定）
            best_ap = min(abs(_to_float(c[0].get("aperture"), 0.0) - aperture) for c in positive)
            pool = [c for c in positive
                    if abs(abs(_to_float(c[0].get("aperture"), 0.0) - aperture) - best_ap) <= 1e-6]
        else:
            # 未知光圈：取最大光圈（暗角最明显，按它校正不会在收小光圈后过冲）
            min_ap = min(_to_float(c[0].get("aperture"), 0.0) for c in positive)
            pool = [c for c in positive
                    if abs(_to_float(c[0].get("aperture"), 0.0) - min_ap) <= 1e-6]
        # 同光圈下优先对焦在无穷远（distance 最大）的一档
        max_dist = max(_to_float(p.get("distance"), 0.0) for p, _ in pool)
        at_dist = [c for c in pool
                   if abs(_to_float(c[0].get("distance"), 0.0) - max_dist) <= 1e-6]
        if at_dist:
            pool = at_dist
    return pool[0]


def _lensfun_entry_to_profile(entry: dict, focal: float, aperture: float = 0.0) -> dict | None:
    dist = _choose_lensfun_distortion(entry, focal)
    vig = _choose_lensfun_vignette(entry, focal, aperture)
    if dist is None and vig is None:
        return None
    k1 = k2 = k3 = 0.0
    if dist is not None:
        try:
            k1, k2, k3 = _fit_distortion_coeffs(dist[1])
        except Exception:
            k1 = k2 = k3 = 0.0
    v1 = v2 = v3 = 0.0
    if vig is not None:
        v1, v2, v3 = vig[1]
    lens_name = entry.get("model") or ""
    return normalize_lens({
        "name": lens_name or "lensfun 镜头配置",
        "lens": lens_name,
        "camera": entry.get("maker") or "",
        "k1": k1, "k2": k2, "k3": k3,
        "v1": v1, "v2": v2, "v3": v3,
        # lensfun 的经典畸变/暗角模型半径以画面角点为 1（半对角线），
        # 与 apply_lens_correction 在无焦距信息时的归一化一致
        "focal_length": 0.0,
        "crop_factor": entry.get("crop") or 1.0,
    })


def profile_from_entry(entry: dict, focal: float = 0.0, aperture: float = 0.0) -> dict | None:
    """由解析出的 lensfun 镜头条目生成归一化后的镜头校正参数（供内置镜头库调用）。"""
    return _lensfun_entry_to_profile(entry, focal, aperture)


def _match_lens_entry(entries: list, lens_name: str):
    target = str(lens_name or "").strip().lower()
    if not target:
        return None
    for entry in entries:
        if (entry.get("model") or "").strip().lower() == target:
            return entry
    matches = [e for e in entries if target in (e.get("model") or "").lower()]
    if len(matches) == 1:
        return matches[0]

    def norm(text: str) -> str:
        return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text.lower())

    def shortest(candidates):
        """多个命中时取标准名最短的那个：基础镜头优先于 +1.4x/+2x 增倍镜等更长变体。"""
        lengths = [len(norm(e.get("model") or "")) for e in candidates]
        best = [e for e, length in zip(candidates, lengths) if length == min(lengths)]
        return best[0] if len(best) == 1 else None

    key = norm(target)
    if not key:
        return None
    exact = [e for e in entries if norm(e.get("model") or "") == key]
    if exact:
        return exact[0]
    if matches:
        return shortest(matches)
    fuzzy = [e for e in entries
             if key in norm(e.get("model") or "") or norm(e.get("model") or "") in key]
    if fuzzy:
        return shortest(fuzzy)
    return None


def _parse_lensfun(root, lens_name: str | None = None, focal: float = 0.0,
                  aperture: float = 0.0) -> dict | None:
    """解析 lensfun 数据库 XML（一个文件可含多支镜头）或单支/片段形式。

    多支镜头且未指定 lens_name 时抛出 LensSelectionRequired。
    """
    entries = []
    for elem in root.iter():
        if _local(elem.tag) != "lens":
            continue
        entry = _lensfun_entry(elem)
        if entry["distortion"] or entry["vignetting"]:
            entries.append(entry)
    if not entries:
        # 允许直接传单个 <distortion>/<vignetting> 片段（没有 <lens> 包裹）
        fragment = _lensfun_entry(root)
        if fragment["distortion"] or fragment["vignetting"]:
            entries = [fragment]
    if not entries:
        return None
    chosen = _match_lens_entry(entries, lens_name) if lens_name else None
    if chosen is None:
        if len(entries) > 1:
            names = [e.get("model") or f"镜头 {i + 1}" for i, e in enumerate(entries)]
            raise LensSelectionRequired(names)
        chosen = entries[0]
    return _lensfun_entry_to_profile(chosen, focal, aperture)


def load_lensfun_entries(path: str) -> list:
    """读取一个 lensfun 数据库 XML，返回其中带畸变/暗角标定的镜头条目列表。"""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        root = ET.fromstring(fh.read())
    entries = []
    for elem in root.iter():
        if _local(elem.tag) != "lens":
            continue
        entry = _lensfun_entry(elem)
        if entry["distortion"] or entry["vignetting"]:
            entries.append(entry)
    return entries


def _pil_exif_lens_hint(image_path: str):
    """用 Pillow 读普通图片（JPEG/TIFF/PNG 等带 EXIF 的格式）的镜头型号与焦距。"""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return (None, 0.0)
            sub = {}
            try:
                sub = exif.get_ifd(0x8769) or {}
            except Exception:
                sub = {}
            lens_model = str(sub.get(0xA434) or exif.get(0xA434) or "").strip()
            raw_focal = sub.get(0x920A) or exif.get(0x920A)
            focal = float(raw_focal) if raw_focal is not None else 0.0
            return (lens_model or None, focal)
    except Exception:
        return (None, 0.0)


def _pil_exif_lens_info(image_path: str):
    """Pillow 读普通图片 EXIF：返回 (镜头型号, 焦距 mm, 光圈 f)；读不到返回 (None, 0.0, 0.0)。"""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            exif = img.getexif()
            if not exif:
                return (None, 0.0, 0.0)
            sub = {}
            try:
                sub = exif.get_ifd(0x8769) or {}
            except Exception:
                sub = {}
            lens_model = str(sub.get(0xA434) or exif.get(0xA434) or "").strip()
            raw_focal = sub.get(0x920A) or exif.get(0x920A)
            focal = float(raw_focal) if raw_focal is not None else 0.0
            aperture = 0.0
            f_number = sub.get(0x829D) or exif.get(0x829D)
            if f_number is not None:
                try:
                    aperture = float(f_number)
                except (TypeError, ValueError):
                    aperture = 0.0
            if aperture <= 0:
                apex = sub.get(0x9202) or exif.get(0x9202)
                if apex is not None:
                    try:
                        aperture = 2.0 ** (float(apex) / 2.0)
                    except (TypeError, ValueError, OverflowError):
                        aperture = 0.0
            return (lens_model or None, focal, aperture)
    except Exception:
        return (None, 0.0, 0.0)


def exif_lens_info(image_path: str):
    """尽力从图片/RAW 元数据读取 (镜头型号, 焦距 mm, 光圈 f)，用于自动匹配镜头校正配置。

    普通图片走 Pillow EXIF；RAW（CR2/CR3/NEF/ARW 等 Pillow 打不开）走 rawpy，
    rawpy 的 lens.model 是不带厂商前缀的型号（如 "EF70-200mm f/4L IS USM"），
    匹配时由 normalize 后的字符串比较兜底。
    """
    if not image_path:
        return (None, 0.0, 0.0)
    lens_model, focal, aperture = _pil_exif_lens_info(image_path)
    if lens_model or focal:
        return (lens_model, focal, aperture)
    try:
        import rawpy

        with rawpy.imread(image_path) as raw:
            lens = getattr(raw, "lens", None)
            model = str(getattr(lens, "model", "") or "").strip() if lens is not None else ""
            other = getattr(raw, "other", None)
            focal = float(getattr(other, "focal_length", 0.0) or 0.0) if other is not None else 0.0
            aperture = float(getattr(other, "aperture", 0.0) or 0.0) if other is not None else 0.0
            return (model or None, focal, aperture)
    except Exception:
        return (None, 0.0, 0.0)


def exif_lens_hint(image_path: str):
    """读取 (镜头型号, 焦距 mm)；等价于 exif_lens_info 的前两项，保留旧接口。"""
    model, focal, _aperture = exif_lens_info(image_path)
    return (model, focal)


def _parse_lcp(attrs: dict[str, list[str]], fallback_name: str) -> dict | None:
    """解析 Adobe LCP（XMP/RDF 属性）里的畸变与暗角系数。"""
    k1 = _first_num(attrs, ("RadialDistortionCoefficient1",))
    k2 = _first_num(attrs, ("RadialDistortionCoefficient2",))
    k3 = _first_num(attrs, ("RadialDistortionCoefficient3",))
    v1 = _first_num(attrs, ("VignetteCoefficient1", "RadialVignetteCoefficient1"))
    v2 = _first_num(attrs, ("VignetteCoefficient2", "RadialVignetteCoefficient2"))
    v3 = _first_num(attrs, ("VignetteCoefficient3", "RadialVignetteCoefficient3"))
    if not any(abs(c) > 1e-6 for c in (k1, k2, k3, v1, v2, v3)):
        return None
    lens_name = _first_str(attrs, ("Lens",))
    camera = _first_str(attrs, ("Camera",))
    focal = _first_num(attrs, ("FocalLength",))
    crop = _first_num(attrs, ("SensorFormatFactor",), 1.0)
    return {
        "name": lens_name or fallback_name or "LCP 镜头配置",
        "lens": lens_name,
        "camera": camera,
        "k1": k1, "k2": k2, "k3": k3,
        "v1": v1, "v2": v2, "v3": v3,
        "focal_length": focal,
        "crop_factor": crop,
    }


def parse_profile(path: str, lens_name: str | None = None, focal: float = 0.0,
                  aperture: float = 0.0) -> dict:
    """读取镜头配置文件（.lcp / .xml / .json），返回归一化后的参数字典。

    lens_name / focal 仅用于 lensfun 数据库 XML（一个文件含多支镜头/多个焦距档）：
    指定镜头名与拍摄焦距，未指定且文件里有多支镜头时抛出 LensSelectionRequired。
    无法解析或找不到有效系数时抛出 ValueError。
    """
    path = str(path)
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read()
    except OSError as e:
        raise ValueError(f"无法读取文件：{e}") from e
    if not text.strip():
        raise ValueError("文件内容为空")
    ext = os.path.splitext(path)[1].lower()
    fallback_name = os.path.splitext(os.path.basename(path))[0]

    profile = None
    if ext == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败：{e}") from e
        if not isinstance(data, dict):
            raise ValueError("JSON 内容不是镜头配置对象")
        profile = dict(data)
        if not profile.get("name"):
            profile["name"] = fallback_name
        profile = normalize_lens(profile)
    else:
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            root = None
        if root is None:
            # 允许把数个并列的 <distortion>/<vignetting> 片段直接存成 .xml
            try:
                root = ET.fromstring(f"<lensfun-fragment>{text}</lensfun-fragment>")
            except ET.ParseError:
                root = None
        if root is not None:
            profile = _parse_lensfun(root, lens_name=lens_name, focal=focal, aperture=aperture)
        if profile is None:
            attrs = _collect_attrs(text)
            if attrs:
                profile = _parse_lcp(attrs, fallback_name)
        if profile is not None:
            profile = normalize_lens(profile)
    if profile is None:
        raise ValueError(
            "没有在文件中找到有效的畸变或暗角系数（支持 Adobe .lcp、lensfun .xml 与 JSON）"
        )
    return profile


def lens_summary(profile: dict) -> str:
    """给界面显示的简短参数说明。"""
    p = normalize_lens(profile)
    if p is None:
        return ""
    return (
        f"畸变 k1={p['k1']:.4g} k2={p['k2']:.4g} k3={p['k3']:.4g}；"
        f"暗角 v1={p['v1']:.4g} v2={p['v2']:.4g} v3={p['v3']:.4g}"
    )


# ---------- 图像校正 ----------

def _normalization_pixels(width: int, height: int, profile: dict) -> float:
    """计算归一化半径用的像素长度：优先按焦距/裁切系数推算焦距像素。"""
    focal = profile.get("focal_length", 0.0)
    crop = profile.get("crop_factor", 1.0) or 1.0
    if focal > 0 and width > 0:
        # 36mm 全画幅宽度 / 裁切系数 = 传感器宽度(mm)
        focal_px = focal * width * crop / 36.0
        if focal_px >= 0.05 * max(width, height):
            return focal_px
    return math.hypot(width, height) / 2.0


def apply_lens_correction(image, lens):
    """对 PIL RGB 图像做镜头畸变与暗角校正，返回新图像。"""
    from PIL import Image

    profile = normalize_lens(lens)
    if profile is None:
        return image.copy()
    d_strength = profile["distortion_strength"] / 100.0
    v_strength = profile["vignette_strength"] / 100.0
    k1, k2, k3 = profile["k1"], profile["k2"], profile["k3"]
    v1, v2, v3 = profile["v1"], profile["v2"], profile["v3"]
    has_d = d_strength > 0 and any(abs(c) > 1e-6 for c in (k1, k2, k3))
    has_v = v_strength > 0 and any(abs(c) > 1e-6 for c in (v1, v2, v3))
    if not (has_d or has_v):
        return image.copy()

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    height, width = arr.shape[:2]
    if width == 0 or height == 0:
        return rgb.copy()

    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    norm_px = _normalization_pixels(width, height, profile)
    inv_norm2 = 1.0 / (norm_px * norm_px)

    zoom = 1.0
    if has_d:
        r_corner = math.hypot(width / 2.0, height / 2.0) / norm_px
        r2 = r_corner * r_corner
        f_corner = 1.0 + (k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2) * d_strength
        if f_corner > 1.0:
            zoom = 1.0 / f_corner

    out = np.empty((height, width, 3), dtype=np.uint8)
    chunk_rows = max(32, min(256, height))
    for row0 in range(0, height, chunk_rows):
        row1 = min(height, row0 + chunk_rows)
        yy, xx = np.mgrid[row0:row1, 0:width].astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        r2 = (dx * dx + dy * dy) * inv_norm2

        if has_d:
            r4 = r2 * r2
            poly = 1.0 + (k1 * r2 + k2 * r4 + k3 * r4 * r2) * d_strength
            np.maximum(poly, 0.05, out=poly)
            factor = poly * zoom
            sx = dx * factor
            sy = dy * factor
        else:
            sx = dx
            sy = dy

        sx = np.clip(sx + cx, 0.0, width - 1.0)
        sy = np.clip(sy + cy, 0.0, height - 1.0)
        x0 = np.floor(sx).astype(np.int32)
        y0 = np.floor(sy).astype(np.int32)
        x1 = np.minimum(x0 + 1, width - 1)
        y1 = np.minimum(y0 + 1, height - 1)
        fx = (sx - x0)[..., None]
        fy = (sy - y0)[..., None]
        c00 = arr[y0, x0]
        c10 = arr[y0, x1]
        c01 = arr[y1, x0]
        c11 = arr[y1, x1]
        chunk = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + \
                (c01 * (1.0 - fx) + c11 * fx) * fy

        if has_v:
            r4 = r2 * r2
            vpoly = 1.0 + v1 * r2 + v2 * r4 + v3 * r4 * r2
            # 暗角多项式在画面极角容易过冲（lensfun 数据里有不少镜头 k1+k2+k3≈0
            # 甚至为负，角点理论增益可达几十倍）；把提亮上限限制在 2 倍（约 +1 EV），
            # 避免四角被直接拉爆成死白。系数大于 1（画面中心被压暗的反常数据）也不放大。
            vpoly = np.clip(vpoly, 1.0 / MAX_VIGNETTE_GAIN, 1.0)
            gain_full = 1.0 / vpoly
            gain = 1.0 + (gain_full - 1.0) * v_strength
            chunk = chunk * gain[..., None]

        out[row0:row1] = np.clip(chunk * 255.0 + 0.5, 0, 255).astype(np.uint8)

    return Image.frombytes("RGB", (width, height), out.tobytes())


def apply_lens_correction_region(image, lens, box, scale=1.0):
    """只计算镜头校正后输出图 ``box`` 区域（全图像素坐标，右/下不含）。

    scale: 输出缩放比例（1.0 = 全分辨率；<1 时按比例输出，供放大倍率不高时
        的视口渲染，像素总数与屏幕需求相当）。坐标归一化、暗角半径与自动
    缩放都按整张 ``image`` 的尺寸计算，因此与「整图校正后裁剪/缩放」一致。
    """
    from PIL import Image

    profile = normalize_lens(lens)
    width, height = image.size
    x0, y0, x1, y1 = (int(v) for v in box)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("镜头校正区域为空")
    scale = max(0.01, float(scale))
    out_w = max(1, int(round((x1 - x0) * scale)))
    out_h = max(1, int(round((y1 - y0) * scale)))

    if profile is None:
        crop = image.crop((x0, y0, x1, y1))
        if crop.size != (out_w, out_h):
            crop = crop.resize((out_w, out_h), Image.LANCZOS)
        return crop

    d_strength = profile["distortion_strength"] / 100.0
    v_strength = profile["vignette_strength"] / 100.0
    k1, k2, k3 = profile["k1"], profile["k2"], profile["k3"]
    v1, v2, v3 = profile["v1"], profile["v2"], profile["v3"]
    has_d = d_strength > 0 and any(abs(c) > 1e-6 for c in (k1, k2, k3))
    has_v = v_strength > 0 and any(abs(c) > 1e-6 for c in (v1, v2, v3))
    if not (has_d or has_v):
        crop = image.crop((x0, y0, x1, y1))
        if crop.size != (out_w, out_h):
            crop = crop.resize((out_w, out_h), Image.LANCZOS)
        return crop

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    norm_px = _normalization_pixels(width, height, profile)
    inv_norm2 = 1.0 / (norm_px * norm_px)

    zoom = 1.0
    if has_d:
        r_corner = math.hypot(width / 2.0, height / 2.0) / norm_px
        r2c = r_corner * r_corner
        f_corner = 1.0 + (k1 * r2c + k2 * r2c * r2c + k3 * r2c * r2c * r2c) * d_strength
        if f_corner > 1.0:
            zoom = 1.0 / f_corner

    # 计算输出区域在源图上需要的包围盒：畸变会把像素从更远的源位置拉过来
    if has_d:
        gx = np.linspace(x0, max(x0, x1 - 1), 9, dtype=np.float32)
        gy = np.linspace(y0, max(y0, y1 - 1), 9, dtype=np.float32)
        gxs, gys = np.meshgrid(gx, gy)
        dxs = gxs - cx
        dys = gys - cy
        r2s = (dxs * dxs + dys * dys) * inv_norm2
        r4s = r2s * r2s
        polys = 1.0 + (k1 * r2s + k2 * r4s + k3 * r4s * r2s) * d_strength
        np.maximum(polys, 0.05, out=polys)
        facs = polys * zoom
        sx_min = float((dxs * facs + cx).min())
        sx_max = float((dxs * facs + cx).max())
        sy_min = float((dys * facs + cy).min())
        sy_max = float((dys * facs + cy).max())
        bx0 = max(0, int(math.floor(sx_min)) - 2)
        bx1 = min(width - 1, int(math.ceil(sx_max)) + 2)
        by0 = max(0, int(math.floor(sy_min)) - 2)
        by1 = min(height - 1, int(math.ceil(sy_max)) + 2)
    else:
        bx0, by0, bx1, by1 = x0, y0, x1 - 1, y1 - 1

    crop_u8 = np.asarray(rgb.crop((bx0, by0, bx1 + 1, by1 + 1)), dtype=np.uint8)
    sh, sw = crop_u8.shape[:2]
    # 输出像素远小于源包围盒时（低倍放大）只把采样到的像素转 float，省内存和时间
    use_float = sw * sh <= out_w * out_h * 4
    src = crop_u8.astype(np.float32) / 255.0 if use_float else crop_u8

    xs = (x0 + (np.arange(out_w, dtype=np.float32) + 0.5) / scale - 0.5)[None, :]
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    chunk_rows = max(32, min(256, out_h))
    for row0 in range(0, out_h, chunk_rows):
        row1 = min(out_h, row0 + chunk_rows)
        ys = (y0 + (np.arange(row0, row1, dtype=np.float32) + 0.5) / scale - 0.5)[:, None]
        dx = xs - cx
        dy = ys - cy
        r2 = (dx * dx + dy * dy) * inv_norm2
        if has_d:
            r4 = r2 * r2
            poly = 1.0 + (k1 * r2 + k2 * r4 + k3 * r4 * r2) * d_strength
            np.maximum(poly, 0.05, out=poly)
            factor = poly * zoom
            sx = dx * factor + cx
            sy = dy * factor + cy
        else:
            sx = xs + np.zeros_like(ys)
            sy = ys + np.zeros_like(xs)
        sx = np.clip(sx - bx0, 0.0, sw - 1.0)
        sy = np.clip(sy - by0, 0.0, sh - 1.0)
        ix0 = np.floor(sx).astype(np.int32)
        iy0 = np.floor(sy).astype(np.int32)
        ix1 = np.minimum(ix0 + 1, sw - 1)
        iy1 = np.minimum(iy0 + 1, sh - 1)
        fx = (sx - ix0)[..., None]
        fy = (sy - iy0)[..., None]
        c00 = src[iy0, ix0]
        c10 = src[iy0, ix1]
        c01 = src[iy1, ix0]
        c11 = src[iy1, ix1]
        if not use_float:
            c00 = c00.astype(np.float32) / 255.0
            c10 = c10.astype(np.float32) / 255.0
            c01 = c01.astype(np.float32) / 255.0
            c11 = c11.astype(np.float32) / 255.0
        chunk = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + \
                (c01 * (1.0 - fx) + c11 * fx) * fy
        if has_v:
            r4 = r2 * r2
            vpoly = 1.0 + v1 * r2 + v2 * r4 + v3 * r4 * r2
            vpoly = np.clip(vpoly, 1.0 / MAX_VIGNETTE_GAIN, 1.0)
            gain_full = 1.0 / vpoly
            gain = 1.0 + (gain_full - 1.0) * v_strength
            chunk = chunk * gain[..., None]
        out[row0:row1] = np.clip(chunk * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.frombytes("RGB", (out_w, out_h), out.tobytes())


def lens_output_to_source_norm(profile, width, height, x01, y01):
    """校正后（输出）归一化坐标 → 原始（源图）归一化坐标，只考虑径向畸变。

    坐标约定与 apply_lens_correction 一致：像素中心在整数索引处，
    归一化坐标 (0~1) 对应像素 ix 的中心为 (ix+0.5)/宽。
    没有畸变系数或畸变强度为 0 时原样返回。
    """
    p = normalize_lens(profile)
    if p is None:
        return float(x01), float(y01)
    d_strength = p["distortion_strength"] / 100.0
    k1, k2, k3 = p["k1"], p["k2"], p["k3"]
    if not (d_strength > 0 and any(abs(c) > 1e-6 for c in (k1, k2, k3))):
        return float(x01), float(y01)

    fw, fh = max(1.0, float(width)), max(1.0, float(height))
    cx, cy = (fw - 1.0) / 2.0, (fh - 1.0) / 2.0
    norm_px = _normalization_pixels(int(round(fw)), int(round(fh)), p)
    inv_norm2 = 1.0 / (norm_px * norm_px)

    r_corner = math.hypot(fw / 2.0, fh / 2.0) / norm_px
    r2c = r_corner * r_corner
    f_corner = 1.0 + (k1 * r2c + k2 * r2c * r2c + k3 * r2c * r2c * r2c) * d_strength
    zoom = 1.0 / f_corner if f_corner > 1.0 else 1.0

    x = float(x01) * fw - 0.5
    y = float(y01) * fh - 0.5
    dx, dy = x - cx, y - cy
    r2 = (dx * dx + dy * dy) * inv_norm2
    poly = 1.0 + (k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2) * d_strength
    if poly < 0.05:
        poly = 0.05
    factor = poly * zoom
    sx = dx * factor + cx
    sy = dy * factor + cy
    return (sx + 0.5) / fw, (sy + 0.5) / fh


def lens_output_gain_norm(profile, width, height, x01, y01):
    """校正后（输出）归一化坐标处的暗角校正增益（线性倍数，1 表示不变）。"""
    p = normalize_lens(profile)
    if p is None:
        return 1.0
    v_strength = p["vignette_strength"] / 100.0
    v1, v2, v3 = p["v1"], p["v2"], p["v3"]
    if not (v_strength > 0 and any(abs(c) > 1e-6 for c in (v1, v2, v3))):
        return 1.0
    fw, fh = max(1.0, float(width)), max(1.0, float(height))
    cx, cy = (fw - 1.0) / 2.0, (fh - 1.0) / 2.0
    norm_px = _normalization_pixels(int(round(fw)), int(round(fh)), p)
    x = float(x01) * fw - 0.5
    y = float(y01) * fh - 0.5
    dx, dy = x - cx, y - cy
    r2 = (dx * dx + dy * dy) / (norm_px * norm_px)
    r4 = r2 * r2
    vpoly = 1.0 + v1 * r2 + v2 * r4 + v3 * r4 * r2
    vpoly = min(1.0, max(vpoly, 1.0 / MAX_VIGNETTE_GAIN))
    gain_full = 1.0 / vpoly
    return 1.0 + (gain_full - 1.0) * v_strength
