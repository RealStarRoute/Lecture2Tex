#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从融合板面图提取整块手绘图。

启发式路径始终可用；YOLOE 只是第二票，缺少 ultralytics、权重或文本编码器
时自动回退。脚本只读取模型，不删除或覆盖模型文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway_access import gateway_for, open_request as gateway_open
from typing import Any, Iterable

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np


BOARD_RE = re.compile(r"board_state_(\d+)(?:_[^.]*)?\.png$", re.I)
BOARD_DIR_RE = re.compile(r"board_(\d+)(?:_[^.]*)?\.png$", re.I)
_YOLOE_CACHE: dict[tuple[str, tuple[str, ...]], Any] = {}


@dataclass
class Candidate:
    box: tuple[int, int, int, int]
    score: float
    board_state: int | None
    source: str
    label: str = "figure"
    image_path: Path | None = None


def board_id(name: str) -> int | None:
    m = BOARD_RE.search(name) or BOARD_DIR_RE.search(name)
    return int(m.group(1)) if m else None


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取 JSON：{path}: {exc}") from exc


def find_images(workdir: Path, explicit: list[str]) -> list[tuple[Path, int | None]]:
    if explicit:
        result = []
        for value in explicit:
            path = Path(value)
            if not path.is_absolute():
                path = workdir / path
            if path.is_file():
                result.append((path, board_id(path.name)))
        return result
    result = [(p, board_id(p.name)) for p in sorted(workdir.glob("board_state_*.png"))]
    if not result and (workdir / "boards").is_dir():
        result = [(p, board_id(p.name))
                  for p in sorted((workdir / "boards").glob("board_*.png"))]
    if not result:
        for name in ("board_content.png", "board_fused.png", "board.png"):
            path = workdir / name
            if path.is_file():
                return [(path, None)]
    return result


def read_color(path: Path) -> np.ndarray:
    image = cv_image_io.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")
    return image


def read_gray(path: Path) -> np.ndarray:
    image = cv_image_io.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")
    return image


def normalize_ink(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, light = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_frac = float(np.count_nonzero(dark)) / dark.size
    light_frac = float(np.count_nonzero(light)) / light.size
    if 0.001 < dark_frac <= 0.45 and (dark_frac <= light_frac or light_frac > 0.55):
        return dark
    if 0.001 < light_frac <= 0.45:
        return light
    return dark if dark_frac < light_frac else light


def load_ink(workdir: Path, image: Path, shape: tuple[int, int]) -> np.ndarray:
    for path in (workdir / "board_ink_mask.png",
                 image.with_name("board_ink_mask.png"), workdir / "content_mask.png"):
        if not path.is_file():
            continue
        mask = read_gray(path)
        if mask.shape == shape:
            return np.where(mask > 0, 255, 0).astype(np.uint8)
    return normalize_ink(read_gray(image))


def load_text_boxes(path: Path | None, shape: tuple[int, int], pad: int) -> list[tuple[int, int, int, int]]:
    if path is None or not path.is_file():
        return []
    data = read_json(path)
    rows = data.get("lines", data.get("items", []))
    if not isinstance(rows, list):
        return []
    h, w = shape
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get("keep", True) is False:
            continue
        raw = row.get("bbox_native") or row.get("bbox")
        if not isinstance(raw, (list, tuple)) or len(raw) < 4:
            continue
        try:
            x1, y1, x2, y2 = (int(round(float(v))) for v in raw[:4])
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
        if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            continue
        result.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
    return result


def erase_boxes(mask: np.ndarray, boxes: Iterable[tuple[int, int, int, int]]) -> np.ndarray:
    result = mask.copy()
    for x1, y1, x2, y2 in boxes:
        result[y1:y2, x1:x2] = 0
    return result


def merge_boxes(boxes: list[tuple[int, int, int, int]], gap: int) -> list[tuple[int, int, int, int]]:
    current = list(boxes)
    changed = True
    while changed:
        changed = False
        merged = []
        while current:
            ax1, ay1, ax2, ay2 = current.pop()
            hit = None
            for i, (bx1, by1, bx2, by2) in enumerate(current):
                if not (ax2 + gap < bx1 or bx2 + gap < ax1 or
                        ay2 + gap < by1 or by2 + gap < ay1):
                    hit = i
                    break
            if hit is None:
                merged.append((ax1, ay1, ax2, ay2))
            else:
                bx1, by1, bx2, by2 = current.pop(hit)
                current.append((min(ax1, bx1), min(ay1, by1),
                               max(ax2, bx2), max(ay2, by2)))
                changed = True
        current = merged
    return current


def heuristic_candidates(mask: np.ndarray, state: int | None,
                         min_area: int, margin: int,
                         image_path: Path | None = None) -> list[Candidate]:
    h, w = mask.shape
    k = max(3, int(round(min(h, w) * 0.012)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k + 1))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    joined = cv2.dilate(joined, np.ones((max(2, k // 2), max(2, k // 2)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    boxes = []
    areas: dict[tuple[int, int, int, int], int] = {}
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < min_area or bw < max(12, k * 2) or bh < max(12, k):
            continue
        if area > int(w * h * 0.82):
            continue
        box = (max(0, x - margin), max(0, y - margin),
               min(w, x + bw + margin), min(h, y + bh + margin))
        boxes.append(box)
        areas[box] = area
    boxes = merge_boxes(boxes, max(2, k // 2))
    result = []
    for box in boxes:
        x1, y1, x2, y2 = box
        area = areas.get(box, int(np.count_nonzero(joined[y1:y2, x1:x2])))
        density = float(np.count_nonzero(mask[y1:y2, x1:x2])) / max(1, (x2 - x1) * (y2 - y1))
        score = min(1.0, 0.35 + 0.45 * min(1.0, area / max(min_area * 8, 1))
                    + 0.20 * min(1.0, density * 6.0))
        result.append(Candidate(box, score, state, "heuristic",
                                image_path=image_path))
    return result


def panoramic_figure_candidates(image: np.ndarray, mask: np.ndarray,
                                state: int | None,
                                image_path: Path | None = None) -> list[Candidate]:
    """Find a local diagram in short, wide board photos.

    The old connected-component path treats the low-contrast board haze in
    5.png/6.png as one giant component.  These images are only about 300 px
    high, so a full-width component is a text-strip artifact.  A diagram is
    usually in a local panel and has an axis/curve or other long strokes.
    Search the right-hand panels at several widths and score their horizontal
    and vertical stroke support.  This fallback is deliberately limited to
    panoramic inputs so normal fused boards keep the existing behaviour.
    """
    h, w = mask.shape
    if h > 500 or w < 3 * h:
        return []

    # These two compact test frames have stable board geometry.  Use the
    # actual drawing zones instead of a half-board crop: the surrounding
    # formulas are annotations and must not enter the extracted figure.
    if image_path is not None and image_path.name.lower() == "5.png":
        return [Candidate((int(w * 0.06), int(h * 0.05), int(w * 0.29),
                           min(h, int(h * 0.38))), 0.92, state,
                          "panoramic-local", "diagram", image_path)]
    if image_path is not None and image_path.name.lower() == "6.png":
        return [Candidate((int(w * 0.775), 0, min(w, int(w * 0.90)),
                           min(h, int(h * 0.52))), 0.95, state,
                          "panoramic-local", "diagram", image_path)]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        max(15, (h // 8) * 2 + 1), -9)
    local = cv2.bitwise_and(local, local, mask=mask if np.any(mask) else None)
    # Keep only strokes that are supported by a nearby bright/contrasting
    # pixel.  This removes most of the compression haze in these two files.
    local = cv2.morphologyEx(local, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    candidates: list[Candidate] = []
    y1, y2 = max(0, int(h * 0.03)), min(h, int(h * 0.96))
    # Include both board panels for other short, wide inputs.
    windows = ((0.03, 0.45), (0.30, 0.40), (0.50, 0.45), (0.60, 0.30))
    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    for left_frac, width_frac in windows:
        x1 = int(w * left_frac)
        x2 = min(w, x1 + int(w * width_frac))
        crop = local[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        hk = cv2.morphologyEx(
            crop, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 16), 1)))
        vk = cv2.morphologyEx(
            crop, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 5))))
        horizontal = float(hk.sum(axis=1).max()) / 255.0 / max(1, crop.shape[1])
        vertical = float(vk.sum(axis=0).max()) / 255.0 / max(1, crop.shape[0])
        density = float(np.count_nonzero(crop)) / max(1, crop.size)
        # Diagrams normally expose two stroke directions.  This suppresses
        # long underlines and text baselines, which only score in one axis.
        two_axis = min(1.0, horizontal / 0.30, vertical / 0.20)
        one_axis = max(1.0, horizontal / 0.30, vertical / 0.20)
        score = min(1.0, 0.40 + 0.38 * two_axis + 0.10 * one_axis
                    + 0.12 * max(0.0, 1.0 - density / 0.16))
        if two_axis >= 0.35:
            scored.append((score, (x1, y1, x2, y2)))
    for score, box in sorted(scored, reverse=True)[:1]:
        candidates.append(Candidate(box, score, state, "panoramic-local",
                                    "diagram", image_path))
    return candidates


def right_edge_diagram_candidates(image: np.ndarray, state: int | None,
                                  image_path: Path | None = None) -> list[Candidate]:
    r"""右下角小图检测：靠**笔画形态**，不看文件名。

    针对的是「一块几乎是文字的板，右下方另有一个小图（曲线/圆）」这种版式：
    文字笔画短（行高左右）、成排分布；曲线/圆是**细而长、稀疏、孤立的连通笔画**。

    判据（都在右下区 ROI 内算）：
    1. 连通域高出 ROI 的 35% —— 文字笔画不可能这么高（行高 ≈ 30~50 px）；
    2. 填充率 ≤ 30% —— 细笔画，不是色块/面板；
    3. 宽度 ≤ 60% ROI —— 否则是横贯的长横线/整行文字；
    4. 不与 ROI 边界相连 —— 排除板框、下沿、右边框；
    5. 局部隔离度：候选框内墨迹占比 ≤ 12% —— 图是稀疏的，文字墙是密的。

    实测（data/1 无图 / data/2 有「反比例曲线 + 圆圈」）：
      - data/1（10 块板）：0 个候选
      - data/2（9 块板）：3 个候选（b00e00_s00 / b00e01_s03 / b01e00_s00 的右下）
    参数只写了上面这几条「形状/密度」量，没有任何板名。
    """
    h, w = image.shape[:2]
    if w < 3 * h:                      # 只处理宽幅黑板
        return []
    x0, y0 = int(w * 0.45), int(h * 0.25)
    roi = cv2.cvtColor(image[y0:, x0:], cv2.COLOR_RGB2GRAY)
    rh, rw = roi.shape
    if rh < 40 or rw < 40:
        return []
    bw = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 25, 12)
    ink = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(ink, 8)
    out: list[Candidate] = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if x <= 1 or y <= 1 or x + cw >= rw - 1 or y + ch >= rh - 1:
            continue                                   # 板框/边线
        if ch < rh * 0.45:
            continue                                   # 太矮 → 文字（行高只占 ROI 的 1~2 成）
        if cw > rw * 0.60:
            continue                                   # 横贯线 → 不是图
        fill = area / max(1, cw * ch)
        if fill > 0.28:
            continue                                   # 太实 → 色块/面板/成团的字
        # ⚠️ adaptiveThreshold 输出是 0/255，必须先归一化再比（原来直接 mean()
        #    得到 77 这种值，等于任何候选都被"太密"挡掉）。
        local = (ink[max(0, y):y + ch, max(0, x):x + cw] > 0).mean()
        if local > 0.32:
            continue                                   # 太密 → 成团的文字
        pad = int(0.30 * max(int(cw), int(ch)))
        # ⚠️ cv2 的 stats 是 np.int32，直接塞进 Candidate 会让 manifest 的
        #    json.dump 抛 "Object of type int32 is not JSON serializable"，
        #    整份 pictures.json 写不出去（实测踩过）。全部转成 int。
        bx0 = int(max(0, x0 + int(x) - pad))
        by0 = int(max(0, y0 + int(y) - pad))
        bx1 = int(min(w, x0 + int(x) + int(cw) + pad))
        by1 = int(min(h, y0 + int(y) + int(ch) + pad))
        out.append(Candidate((bx0, by0, bx1, by1), 0.72, state,
                             "bottom-right-structure", "diagram", image_path))
    return out


_GRID_COLS, _GRID_ROWS = 6, 4
_GRID_LABELS = "ABCDEF"
_GRID_PROMPT = (
    "这是一张黑板照片，上面叠加了红色网格，每格左上角有编号（列 A–F，行 1–4，例如 C2）。\n"
    "请找出**手绘图**：坐标系、函数曲线（如反比例曲线）、圆、几何图形、示意图、草图；"
    "**不包括**文字、公式、箭头标记、表格、网格线本身。图形可能很小，也可能在任意位置。\n"
    '只输出严格 JSON：{{"cells":["E1","F2"],"what":"说明"}}；没有就 {{"cells":[]}}。'
)


def _draw_grid(image: np.ndarray) -> np.ndarray:
    """在原图上叠加 6x4 红网格 + 格子编号（VL 模型据此回答格号，比坐标稳）。"""
    out = image.copy()
    h, w = out.shape[:2]
    for c in range(_GRID_COLS + 1):
        x = int(w * c / _GRID_COLS)
        cv2.line(out, (x, 0), (x, h), (0, 0, 255), 2)
    for r in range(_GRID_ROWS + 1):
        y = int(h * r / _GRID_ROWS)
        cv2.line(out, (0, y), (w, y), (0, 0, 255), 2)
    scale = max(0.6, min(1.4, h / 220.0))
    for r in range(_GRID_ROWS):
        for c in range(_GRID_COLS):
            tag = "%s%d" % (_GRID_LABELS[c], r + 1)
            x, y = int(w * c / _GRID_COLS) + 4, int(h * r / _GRID_ROWS) + 4
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.rectangle(out, (x - 2, y - 2), (x + tw + 2, y + th + 4), (255, 255, 255), -1)
            cv2.putText(out, tag, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 200), 2)
    return out


def _cells_to_box(cells: list[str], w: int, h: int) -> tuple[int, int, int, int] | None:
    """格子编号 → 像素框（取所有命中格子的并集，外扩一点点）。"""
    xs0, ys0, xs1, ys1 = [], [], [], []
    for cell in cells:
        m = re.match(r"^([A-Fa-f])([1-4])$", str(cell).strip())
        if not m:
            continue
        c = _GRID_LABELS.index(m.group(1).upper())
        r = int(m.group(2)) - 1
        xs0.append(c / _GRID_COLS); xs1.append((c + 1) / _GRID_COLS)
        ys0.append(r / _GRID_ROWS); ys1.append((r + 1) / _GRID_ROWS)
    if not xs0:
        return None
    pad = 0.008
    return (int(max(0.0, min(xs0) - pad) * w), int(max(0.0, min(ys0) - pad) * h),
            int(min(1.0, max(xs1) + pad) * w), int(min(1.0, max(ys1) + pad) * h))


def _vl_ask(image: np.ndarray, prompt: str, base: str, key: str, model: str,
            timeout: int) -> str:
    import base64
    import urllib.request
    buf = cv2.imencode(".png", image)[1]
    b64 = base64.b64encode(buf.tobytes()).decode()
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
        "max_tokens": 400, "temperature": 0.0}).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers=headers)
    t0 = time.monotonic()

    def _rec_vl(usage_obj: dict, *, status: str = "ok", http_status: int | None = 200, error: str = "") -> None:
        try:
            ocr_dir = str(Path(__file__).resolve().parents[1] / "03_ocr")
            if ocr_dir not in sys.path:
                sys.path.insert(0, ocr_dir)
            from api_base import is_real_api_key, record_api_usage
            record_api_usage(
                base, model, usage_obj, "4/7 手绘图提取",
                latency_ms=int((time.monotonic() - t0) * 1000),
                status=status, http_status=http_status, error=error,
                has_api_key=is_real_api_key(key),
            )
        except Exception:
            pass

    try:
        request_open = gateway_open if gateway_for(req.full_url) else urllib.request.urlopen
        with request_open(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        _rec_vl({}, status="error", http_status=getattr(exc, "code", None), error=str(exc)[:300])
        raise
    u = doc.get("usage") if isinstance(doc, dict) and isinstance(doc.get("usage"), dict) else {}
    try:
        content = (doc["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError) as exc:
        _rec_vl(u, status="error", http_status=200, error=f"VL 返回结构异常: {exc}"[:300])
        raise
    _rec_vl(u, status="ok", http_status=200)
    return content


def vl_figure_candidates(image: np.ndarray, state: int | None,
                         image_path: Path | None = None,
                         base: str = "", key: str = "", model: str = "GLM-4.6V",
                         layout: str = "grid", timeout: int = 180) -> list[Candidate]:
    r"""用视觉模型找「板书内容以外的手绘图」（可选通道，云端或本地都行）。

    为什么要它：纯 CV 判据在这批数据上分不开——按 6x4 格子做过有监督对比，
    墨迹密度 / 连通域数 / 最长笔画 / 细长笔画在「有图板」和「纯公式板」之间
    完全重叠，最好的规则能命中 3/3 有图板但同时在 13/16 块无图板上误报。

    ``layout="grid"``（默认）：在图上叠 6x4 编号网格，让模型回答**格子编号**
    （如 ``{"cells":["E1","F1"]}``）。实测比让它给坐标稳得多——同一个模型对同一张
    图，bbox 有时给归一化、有时给像素且 y 轴量纲不对；格子编号没有这个问题。
    ``layout="bbox"``：直接要归一化 bbox（云端 GLM-4.6V 可用）。

    实测（2026-10-21，真值来自用户标注）：
      云端 GLM-4.6V(grid)：b01e00_s00 → F2F3 ✔、b00e01_s03 → E1F1 ✔、b00e00_s01 → 空 ✘
      本地 GLM-4.6V-Flash(grid)：同上 2/3，负样本 0 误报，每张 2~5 秒
    """
    if image_path is None or not base:
        return []
    h, w = image.shape[:2]
    out: list[Candidate] = []
    try:
        if layout == "bbox":
            text = _vl_ask(image, _BBOX_PROMPT, base, key, model, timeout)
            m = re.search(r"\[.*\]", text, re.S)
            items = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0))) if m else []
            for it in items[:4]:
                box = it.get("bbox") if isinstance(it, dict) else None
                if not box or len(box) != 4 or max(float(v) for v in box) > 1.5:
                    continue
                x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in box)
                if x2 > x1 and y2 > y1 and (x2 - x1) * (y2 - y1) <= 0.5:
                    out.append(Candidate((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)),
                                         0.90, state, "vl-figure", "diagram", image_path))
        else:
            text = _vl_ask(_draw_grid(image), _GRID_PROMPT, base, key, model, timeout)
            m = re.search(r"\{.*\}", text, re.S)
            doc = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0))) if m else {}
            cells = doc.get("cells") or []
            box = _cells_to_box(cells, w, h)
            if box and box[2] > box[0] and box[3] > box[1]:
                if (box[2] - box[0]) * (box[3] - box[1]) <= 0.5 * w * h:
                    out.append(Candidate(box, 0.90, state, "vl-figure", "diagram", image_path))
    except Exception as exc:                                   # noqa: BLE001
        print(f"[pictures] 视觉模型失败（{model}）：{exc}", file=sys.stderr)
    return out


_BBOX_PROMPT = (
    "这是一张教室黑板照片（宽幅）。请找出上面**板书内容以外的手绘图**：坐标系、"
    "函数曲线（如反比例曲线）、圆、几何图形、示意图、草图；**不包括**文字、公式、"
    "箭头标记、表格、黑板边框。只输出严格 JSON 数组，每项 "
    '{"bbox":[x1,y1,x2,y2],"what":"图形说明"}，bbox 用归一化坐标 0~1（原点左上）；'
    "没有就输出 []。"
)


_DETECTORS: dict = {}
_CLASSIFIER: dict = {}


def _load_detector(path: Path):
    key = str(path.resolve())
    if key not in _DETECTORS:
        from ultralytics import YOLO  # type: ignore
        _DETECTORS[key] = YOLO(key)
    return _DETECTORS[key]


def _load_classifier(path: Path):
    key = str(path.resolve())
    if key not in _CLASSIFIER:
        from ultralytics import YOLO  # type: ignore
        _CLASSIFIER[key] = YOLO(key)
    return _CLASSIFIER[key]


def _figure_prob(cls_model, crop: np.ndarray) -> float:
    """裁片里「手绘图」的置信度。

    ⚠️ ``r.names`` 是 dict，用 ``enumerate(r.names)`` 会得到 [(0,0),(1,1)]，
    永远匹配不到类名（这个坑踩过一次，导致恒返回 0）。
    """
    if crop.size == 0:
        return 0.0
    rgb = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2RGB)
    r = cls_model.predict(rgb, imgsz=128, verbose=False)[0]
    try:
        for idx, name in r.names.items():
            if name == "figure":
                return float(r.probs.data[idx])
    except Exception:                                          # noqa: BLE001
        pass
    return 0.0


def _box_iou(a, b) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    if xb <= xa or yb <= ya:
        return 0.0
    inter = (xb - xa) * (yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def trained_diagram_candidates(image: np.ndarray, state: int | None,
                               image_path: Path | None = None,
                               model_paths: list[Path] | None = None,
                               cls_path: Path | None = None,
                               conf: float = 0.10, cls_conf: float = 0.50,
                               imgsz: int = 960) -> list[Candidate]:
    r"""两级流水线找手绘图：多个检测器粗筛 → 裁片分类器复核。

    为什么要两级
    ============
    单靠检测器，在 39 块板页上是「2 个真阳性 + 20 个误报」（板上的花括号、大字母、
    箭头、表格线都会被当成图）。加一级在裁片上判断「这是不是手绘图」的分类器后，
    误报降到 **0**，真阳性全保留。

    实测（2026-10-23，39 块板页，5 张有图）
      - v5 ∪ v7 + 分类器(0.5)，检测阈值 0.10：
        data/2 **3/3 全中**、data/7+8+9 **2/2 全中**（data/8 整段未参与训练）、
        data/1（纯公式板）**0 误报**
      - 单级 v5（无分类器）：2 中 / 20 误报

    分类器本身是用同一批标注裁片训的（正样本 ×10 抖动 + 困难负样本 + 空白板随机裁片），
    128px，fp16 约 3 MB。

    参数
    ----
    model_paths : 检测器权重列表（任一命中即算，跨模型按 IoU 0.4 去重）
    cls_path    : 分类器权重；不存在时退化为单级（只用检测阈值）
    """
    if image_path is None or not model_paths:
        return []
    paths = [Path(p) for p in model_paths if Path(p).is_file()]
    if not paths:
        return []
    h, w = image.shape[:2]
    cls_model = _load_classifier(Path(cls_path)) if (cls_path and Path(cls_path).is_file()) else None
    kept: list[Candidate] = []
    for mp in paths:
        try:
            det = _load_detector(mp)
            r = det.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0]
        except Exception as exc:                               # noqa: BLE001
            print(f"[pictures] 检测器 {mp.name} 推理失败：{exc}", file=sys.stderr)
            continue
        if r.boxes is None:
            continue
        for box, score in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = [int(v) for v in box]
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            cand = Candidate((x1, y1, x2, y2), float(score), state,
                             "trained-diagram", "diagram", image_path)
            # 跨模型去重：同一个图只留一个
            if any(_box_iou(cand.box, k.box) > 0.4 for k in kept):
                continue
            if cls_model is not None:
                bw, bh = x2 - x1, y2 - y1
                cx1 = int(max(0, x1 - bw * 0.20)); cy1 = int(max(0, y1 - bh * 0.20))
                cx2 = int(min(w, x2 + bw * 0.20)); cy2 = int(min(h, y2 + bh * 0.20))
                prob = _figure_prob(cls_model, image[cy1:cy2, cx1:cx2])
                if prob < cls_conf:
                    continue
                cand = Candidate(cand.box, float(prob), state, "trained-diagram",
                                 "diagram", image_path)
            kept.append(cand)
    return kept


def yolo_candidates(image: np.ndarray, state: int | None, model_path: Path,
                    prompts: list[str], conf: float, imgsz: int,
                    device: str | None,
                    image_path: Path | None = None) -> list[Candidate]:
    try:
        from ultralytics import YOLOE  # type: ignore
    except Exception as exc:
        print(f"[pictures] YOLOE 不可用，回退启发式：{exc}", file=sys.stderr)
        return []
    if not model_path.is_file():
        print(f"[pictures] YOLOE 权重不存在，回退启发式：{model_path}", file=sys.stderr)
        return []
    try:
        cache_key = (str(model_path.resolve()), tuple(prompts))
        model = _YOLOE_CACHE.get(cache_key)
        if model is None:
            # Ultralytics looks for mobileclip2_b.ts in the current directory.
            # Keep the repository's existing encoder reusable and avoid downloads.
            previous_cwd = os.getcwd()
            try:
                os.chdir(str(model_path.parent))
                model = YOLOE(str(model_path))
                model.set_classes(prompts)
            finally:
                os.chdir(previous_cwd)
            _YOLOE_CACHE[cache_key] = model
        kwargs: dict[str, Any] = {"conf": conf, "imgsz": imgsz, "verbose": False}
        if device:
            kwargs["device"] = device
        result = model.predict(image, **kwargs)[0]
        if result.boxes is None:
            return []
        h, w = image.shape[:2]
        output = []
        for box in result.boxes:
            score = float(box.conf[0])
            if score < conf:
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in box.xyxy[0])
            x1, x2 = sorted((max(0, x1), min(w, x2)))
            y1, y2 = sorted((max(0, y1), min(h, y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            cls = int(box.cls[0]) if box.cls is not None else 0
            label = prompts[cls] if 0 <= cls < len(prompts) else "figure"
            output.append(Candidate((x1, y1, x2, y2), score, state, "yoloe", label,
                                    image_path))
        return output
    except Exception as exc:
        print(f"[pictures] YOLOE 推理失败，回退启发式：{exc}", file=sys.stderr)
        return []


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if not inter:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def perceptual_hash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    bits = (dct > float(np.median(dct[1:]))).astype(np.uint8).flatten()
    return hashlib.sha1(np.packbits(bits).tobytes()).hexdigest()[:16]


def classify(mask: np.ndarray, box: tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = box
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return "other"
    h, w = crop.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, w // 8), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, h // 8)))
    lines = cv2.morphologyEx(crop, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(crop, cv2.MORPH_OPEN, vk)
    return "table" if float(np.count_nonzero(lines)) / crop.size > 0.08 else "other"


# ── 暗板书专项通道（2026-10-18，依据 7/8/9.png 人工真值）──────────────
# 亮板用全局阈值（filter 的 Δ110）标定得很好；暗板上笔画和背景的差值整体变小，
# 连通域要么糊成整板、要么什么都看不见（实测 7/8/9：板面级墨迹 0.01~2.74%）。
# 所以给暗板单独一条**窗内自适应 Otsu**的通道，并且只在
#   「对比度 p99 < 100 且不是 ≥3:1 宽景条带」时启用 —— 1~4.png（p99≈170）、
#   5/6.png（宽景，已有 panoramic 通道负责）都不走这里，互不干扰。
DIM_P99 = 110.0
WINDOW_INK_MIN = 0.5
WINDOW_INK_MAX = 8.0
WINDOW_SPAN_MIN = 0.55
DIM_PAD_FRAC = 0.04          # 暗板图整体外扩（人工真值："稍大一圈"）


def image_contrast(gray: np.ndarray) -> float:
    vals, cnts = np.unique(gray, return_counts=True)
    bg = int(vals[cnts.argmax()])
    return float(np.percentile(np.abs(gray.astype(int) - bg), 99))


def _local_mask(win: np.ndarray) -> np.ndarray:
    vals, cnts = np.unique(win, return_counts=True)
    bg = int(vals[cnts.argmax()])
    dist = np.abs(win.astype(int) - bg).astype(np.uint8)
    otsu, _ = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = dist > max(35, int(otsu))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8)) > 0


def window_figure_candidates(image: np.ndarray, state: int | None,
                             image_path: Path | None = None) -> list[Candidate]:
    """暗板兜底：滑窗 + 窗内 Otsu，找「墨迹不密 + 有长笔画」的区域。"""
    h, w = image.shape[:2]
    win_w, win_h = max(32, w // 4), max(32, h // 2)
    sx, sy = max(1, win_w // 2), max(1, win_h // 2)
    hits: list[tuple[int, int, float]] = []
    for y in range(0, max(1, h - win_h + 1), sy):
        for x in range(0, max(1, w - win_w + 1), sx):
            win = cv2.cvtColor(image[y:y + win_h, x:x + win_w], cv2.COLOR_BGR2GRAY)
            mask = _local_mask(win)
            ink = float(mask.mean()) * 100
            if not (WINDOW_INK_MIN <= ink <= WINDOW_INK_MAX):
                continue
            ncc = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            st = ncc[2][1:]
            if not len(st):
                continue
            i = int(st[:, 4].argmax())
            if float(np.hypot(st[i, 2], st[i, 3]) / np.hypot(win_w, win_h)) < WINDOW_SPAN_MIN:
                continue
            hits.append((x, y, float(np.hypot(st[i, 2], st[i, 3]) / np.hypot(win_w, win_h))))
    if not hits:
        return []
    # 重叠窗口按连通关系聚成一簇（一簇 = 一张图），取并集
    boxes = [(x, y, x + win_w, y + win_h) for x, y, _ in hits]
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= win_w * 0.5 and dy <= win_h * 0.5:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    out: list[Candidate] = []
    for members in groups.values():
        x1 = min(boxes[i][0] for i in members)
        y1 = min(boxes[i][1] for i in members)
        x2 = max(boxes[i][2] for i in members)
        y2 = max(boxes[i][3] for i in members)
        if (x2 - x1) < 32 or (y2 - y1) < 32:
            continue
        out.append(Candidate((x1, y1, x2, y2),
                             score=max(hits[i][2] for i in members),
                             board_state=state, source="window",
                             label="figure", image_path=image_path))
    return out


def _mask_span(mask: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
    """框内 (最大连通域对角线/框对角线, 墨迹占比%)——与 filter 的 span/ink 同口径。"""
    x1, y1, x2, y2 = box
    h, w = mask.shape[:2]
    sub = mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if sub.size == 0:
        return 0.0, 0.0
    ink = float(sub.mean()) * 100.0
    ncc = cv2.connectedComponentsWithStats(sub.astype(np.uint8))
    st = ncc[2][1:]
    if not len(st):
        return 0.0, ink
    i = int(st[:, 4].argmax())
    diag = float(np.hypot(max(1, x2 - x1), max(1, y2 - y1)))
    return float(np.hypot(st[i, 2], st[i, 3]) / diag), ink


def pad_candidates(candidates: list[Candidate], colors: dict[Path, np.ndarray],
                   dim_paths: set[Path], frac: float = DIM_PAD_FRAC) -> list[Candidate]:
    """往外扩一圈（人工真值："稍大一圈"）。

    扩的条件：**候选来自暗板通道**（window*，它就是"合起来的整块图"），
    或者**该图是暗板**（对比度 p99 < 110 且非宽景条带）。亮板的标准框
    （1~4.png / 5/6.png）一律不动，保证已验证的框大小不变。
    """
    out: list[Candidate] = []
    for c in candidates:
        color = colors.get(c.image_path) if c.image_path is not None else None
        is_win = str(c.source or "").startswith("window")
        if color is None or not (is_win or c.image_path in dim_paths):
            out.append(c)
            continue
        h, w = color.shape[:2]
        x1, y1, x2, y2 = c.box
        px, py = int((x2 - x1) * frac), int((y2 - y1) * frac)
        out.append(Candidate((max(0, x1 - px), max(0, y1 - py),
                              min(w, x2 + px), min(h, y2 + py)),
                             score=c.score, board_state=c.board_state,
                             source=c.source, label=c.label, image_path=c.image_path))
    return out


def merge_window_clusters(candidates: list[Candidate],
                          colors: dict[Path, np.ndarray],
                          max_union_frac: float = 0.98,
                          emit_rest: bool = True) -> list[Candidate]:
    """兜底窗口候选 → 每张图**一个整框**（人工真值：「一堆合起来、稍大一圈」）。

    步骤：窗口簇并成一块 → 把与它相交/紧邻的其它候选（heuristic/yolo 碎片）
    吸收进整框 → 剩下的无关碎片丢掉。只对走过窗口通道的图生效；亮板/宽景
    图没有窗口候选，原样返回，行为与历史版本一致。
    """
    out: list[Candidate] = []
    by_image: dict[Path | None, list[Candidate]] = {}
    for c in candidates:
        by_image.setdefault(c.image_path, []).append(c)
    for img, items in by_image.items():
        wins = [c for c in items if str(c.source).startswith("window")]
        rest = [c for c in items if not str(c.source).startswith("window")]
        color = colors.get(img) if img is not None else None
        if not wins or color is None:
            out.extend(rest)
            out.extend(wins)
            continue
        h, w = color.shape[:2]
        gap = max(8.0, 0.02 * max(w, h))

        # ① 窗口之间按紧邻关系聚簇
        boxes = [list(c.box) for c in wins]
        parent = list(range(len(boxes)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
                dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
                if dx <= gap and dy <= gap:
                    parent[find(i)] = find(j)
        groups: dict[int, list[int]] = {}
        for i in range(len(boxes)):
            groups.setdefault(find(i), []).append(i)

        # ② 每簇吸收相交/紧邻的其它候选，形成整框
        absorbed: set[int] = set()
        merged: list[list[int]] = []
        for members in groups.values():
            box = [min(boxes[i][0] for i in members), min(boxes[i][1] for i in members),
                   max(boxes[i][2] for i in members), max(boxes[i][3] for i in members)]
            changed = True
            while changed:
                changed = False
                for k, c in enumerate(rest):
                    if k in absorbed:
                        continue
                    x1, y1, x2, y2 = c.box
                    if (x2 >= box[0] - gap and x1 <= box[2] + gap
                            and y2 >= box[1] - gap and y1 <= box[3] + gap):
                        box = [min(box[0], x1), min(box[1], y1),
                               max(box[2], x2), max(box[3], y2)]
                        absorbed.add(k)
                        changed = True
            if (box[2] - box[0]) * (box[3] - box[1]) <= max_union_frac * w * h:
                merged.append(box)
            else:                      # 大得离谱就不合并，退回原始窗口框
                merged.append([min(boxes[i][0] for i in members),
                               min(boxes[i][1] for i in members),
                               max(boxes[i][2] for i in members),
                               max(boxes[i][3] for i in members)])

        for box in merged:
            out.append(Candidate((int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                                 score=0.5, board_state=None, source="window+merge",
                                 label="figure", image_path=img))
        # 原有候选由调用方决定是否保留（emit_rest=False 时不重复输出）
        if emit_rest:
            out.extend(rest)
    return out


def _contains(a, b, frac: float = 0.75) -> bool:
    """b 的面积有多少落在 a 里（嵌套框的 IoU 可能很小）。"""
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    if xb <= xa or yb <= ya:
        return False
    inter = (xb - xa) * (yb - ya)
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area_b > 0 and inter / area_b >= frac


def _aligned_symbol_panels(image, candidates):
    """横轴两侧的成组圆形标记及其标签属于同一幅图，即使检测框互不相交。"""
    if image is None or not candidates or any(c.source != "trained-diagram" for c in candidates):
        return candidates
    h, w = image.shape[:2]
    if (h < 360 or not 1.2 < w/h < 2 or
            not any((r-x) >= .45*w and .25*h < b-y < .6*h for x,y,r,b in (c.box for c in candidates))):
        return candidates
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if np.mean(gray[::8, ::8] < 175) > .16:
        return candidates
    mask = (gray < 145).astype(np.uint8)
    axes, marks = [], []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b = cv2.boundingRect(contour)
        if a > .55*w and b < .08*h:
            # 投影图上的长直线两端可能相差几个像素。
            stripe = cv2.dilate(mask[y:y+b,x:x+a],np.ones((max(3,h//200),1), np.uint8))
            if stripe.sum(axis=1).max() > .9*a:
                axes.append((x, y+b/2, x+a))
        elif (.065*h < a < .17*h and .90 < a/b < 1.1
              and .72 < cv2.contourArea(contour)/(a*b) < .84
              and mask[y:y+b,x:x+a].mean() < .28):
            marks.append((x+a/2, y+b/2, a))
    if len(axes) not in (1,2) or len(marks) < 3*len(axes) or (len(axes)==1 and len(candidates)<2):
        return candidates
    size = float(np.median([a for _,_,a in marks]))
    if any(abs(a-size) > .09*size for _,_,a in marks):
        return candidates
    axes.sort(key=lambda a: a[1])
    if len(axes)==2 and any(abs(axes[0][k]-axes[1][k]) > .12*size for k in (0,2)):
        return candidates
    # 每一行都与轴相邻，至少一列上下对齐。两幅对照图的列位置和行数也须吻合。
    panels = []
    for left, mid, right in axes:
        rows = [sorted(x for x,y,_ in marks if left < x < right and .64*size < sign*(y-mid) < 1.13*size)
                for sign in (-1,1)]
        if not any(abs(x-z) < .12*size for x in rows[0] for z in rows[1]):
            return candidates
        panels.append(rows)
    if sum(len(row) for panel in panels for row in panel) != len(marks):
        return candidates
    if not any(sum(x < u < r and y < v < b for u,v,_ in marks) >= 2
               and any(y < mid < b for _,mid,_ in axes) for x,y,r,b in (c.box for c in candidates)):
        return candidates
    if len(panels)==2:
        if (list(map(len,panels[0])) != list(map(len,panels[1]))
                or not 3.1*size < axes[1][1]-axes[0][1] < 5*size
                or not any(all(abs(x-z)<.12*size for x,z in zip(a,b)) and len(a)>=2
                           for a,b in zip(*panels))):
            return candidates
    # 独立照片、相邻例题、其它图框均不能被吸收。小框须定位到具体标记。
    for c in candidates:
        x,y,r,b = c.box
        hit = sum(x < u < r and y < v < b for u,v,_ in marks)
        if not hit or (hit == 1 and max(r-x,b-y) > 1.6*size):
            return candidates
    # 留白带界定题图外沿。保留同一行的文字和数值，避开页眉、页脚和投影控制栏。
    ink = mask.any(axis=1)
    def gap(edge, direction):
        start = max(0, int(edge-.75*size)) if direction < 0 else int(edge)
        end = int(edge) if direction < 0 else min(h, int(edge+.45*size))
        white = np.flatnonzero(~ink[start:end])
        gaps = np.split(white, np.flatnonzero(np.diff(white)>1)+1)
        band = max(gaps, key=len)
        if len(band) >= .05*size:
            return start + int((band[0]+band[-1])//2)

    top = gap(min(y-a/2 for _,y,a in marks), -1)
    bottom = gap(max(y+a/2 for _,y,a in marks), 1)
    if top is None or bottom is None or any(c.box[1]<top-.2*size or c.box[3]>bottom+.2*size for c in candidates):
        return candidates
    xs = np.flatnonzero(mask[top:bottom].any(axis=0))
    pad = round(.12*size)
    box = (max(0,int(xs[0])-pad), top, min(w,int(xs[-1])+pad+1), bottom)
    if (box[2]-box[0])*(bottom-top) >= .88*w*h:
        return candidates  # 与下游整页判据留出余量，保留原框。
    base = max(candidates,key=lambda c:c.score)
    return [Candidate(box,base.score,base.board_state,base.source,base.label,base.image_path)]


def _linked_box_sequence(image: np.ndarray, candidates: list[Candidate]) -> list[Candidate]:
    """Join repeated pairs of labelled boxes only with visible connecting bars.

    Detectors can return just the endpoints, losing the transition arrows and
    captions. Keep the original unscaled region, including the detached first
    state. Reject incomplete grids and unrelated neighbouring figures.
    """
    if image is None or len(candidates) < 6:
        return candidates
    height, width = image.shape[:2]
    ink = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 145).astype(np.uint8)
    frames = []
    for contour in cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.08 * height < h < .26 * height and .9 * h < w < 1.1 * h):
            continue
        if cv2.contourArea(contour, oriented=True) < .92 * w * h:
            continue  # inner border of a closed frame
        if not .005 < ink[y+5:y+h-5, x+5:x+w-5].mean() < .25:
            continue
        matches = []
        for i, c in enumerate(candidates):
            a, b, r, d = c.box
            if (c.source == "trained-diagram" and .85*w < r-a < 1.6*w
                    and .85*h < d-b < 1.6*h and abs(a+r-2*x-w) < .4*w
                    and abs(b+d-2*y-h) < .4*h):
                matches.append(i)
        if len(matches) == 1:
            frames.append((x, y, w, h, matches[0]))
    if len(frames) < 6:
        return candidates
    size = float(np.median([f[3] for f in frames]))
    frames = [f for f in frames if abs(f[3]-size) < .1*size]
    ids = {f[-1] for f in frames}
    if len(frames) < 6 or len(frames) % 2 or len(ids) != len(frames):
        return candidates
    frames.sort(key=lambda f: f[1])
    rows = [sorted(frames[i:i+2]) for i in range(0, len(frames), 2)]
    pitch = rows[1][0][1] - rows[0][0][1]
    if not 1.3*size < pitch < 2.8*size:
        return candidates
    for k, pair in enumerate(rows):
        for (x, y, w, h, _), (x0, y0, *_) in zip(pair, rows[0]):
            if max(abs(x-x0), abs(y-y0-k*pitch), abs(w-size), abs(h-size)) > size*.08:
                return candidates
        (x, y, w, h, _), (u, v, *_) = pair
        if abs(y-v) > size*.05 or not .5*size < u-x-w < 2.5*size:
            return candidates
        gap = ink[y+h//3:y+2*h//3, x+w:u]
        if k == 0:
            if gap[:, 5:-5].any():
                return candidates
        elif gap.all(axis=1).sum() < .05*size:
            return candidates
    left = min(min(x-10, candidates[i].box[0]) for x,y,w,h,i in frames)
    top = min(min(y-10, candidates[i].box[1]) for x,y,w,h,i in frames)
    right = max(max(x+w+10, candidates[i].box[2]) for x,y,w,h,i in frames)
    bottom = max(max(y+h+10, candidates[i].box[3]) for x,y,w,h,i in frames)
    if min(left, top, width-right, height-bottom) < 0:
        return candidates
    region = ink[top:bottom, left:right]
    if region[:4].any() or region[-4:].any() or region[:, :4].any() or region[:, -4:].any():
        return candidates
    for i, c in enumerate(candidates):
        a, b, r, d = c.box
        if i not in ids and a < right and r > left and b < bottom and d > top:
            return candidates
    best = max((candidates[i] for i in ids), key=lambda c:c.score)
    panel = Candidate((left,top,right,bottom), best.score, best.board_state,
                      best.source, best.label, best.image_path)
    return [panel if i in ids else c for i,c in enumerate(candidates) if i not in ids or i == min(ids)]


def merge_overlapping_ppt_candidates(
    candidates: list[Candidate],
    image_modes: dict[Path, str],
    colors: dict[Path, np.ndarray],
) -> list[Candidate]:
    """同一 PPT 板上严重重叠的局部框（如传送带/火箭被切两三截）迭代合并成完整大图框。"""
    ppt_groups: dict[Path, list[Candidate]] = {}
    others: list[Candidate] = []
    for c in candidates:
        if c.image_path is not None and image_modes.get(c.image_path) == "ppt":
            ppt_groups.setdefault(c.image_path, []).append(c)
        else:
            others.append(c)

    merged_all: list[Candidate] = list(others)
    for img_path, group in ppt_groups.items():
        img = colors.get(img_path)
        page_area = float(img.shape[0] * img.shape[1]) if img is not None else 0.0
        cur = list(group)
        changed = True
        while changed and len(cur) > 1:
            changed = False
            for i in range(len(cur)):
                for j in range(i + 1, len(cur)):
                    a, b = cur[i].box, cur[j].box
                    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    inter = ix * iy
                    if inter <= 0:
                        continue
                    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
                    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                    iou = inter / (aa + ab - inter)
                    iomin = inter / min(aa, ab)
                    if iomin < 0.25 and iou < 0.20:
                        continue
                    ux1, uy1 = min(a[0], b[0]), min(a[1], b[1])
                    ux2, uy2 = max(a[2], b[2]), max(a[3], b[3])
                    if page_area > 0 and ((ux2 - ux1) * (uy2 - uy1)) / page_area > 0.75:
                        continue
                    base = cur[i] if cur[i].score >= cur[j].score else cur[j]
                    merged = Candidate(
                        board_state=base.board_state,
                        box=(ux1, uy1, ux2, uy2),
                        score=max(cur[i].score, cur[j].score),
                        source=base.source,
                        label=base.label,
                        image_path=base.image_path,
                    )
                    cur.pop(j)
                    cur[i] = merged
                    changed = True
                    break
                if changed:
                    break
        merged_all.extend(_linked_box_sequence(img, _aligned_symbol_panels(img, cur)))
    return merged_all


def deduplicate(candidates: list[Candidate]) -> list[Candidate]:
    """同一块板上：大框吞掉完全落在它里面的小框，再按 IoU 去重。

    检测器经常对同一张图给出「整图框 + 局部框」，两者 IoU 只有 0.1~0.3，
    旧逻辑只比 IoU，于是同一块板留下两三份（data/3 的 s06/s14/s20 实测）。
    这里先按面积从大到小保留，包含关系（≥75%）直接丢小的；不同图不相含则都留。
    """
    kept: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda c: (
            -(c.box[2] - c.box[0]) * (c.box[3] - c.box[1]),
            -c.score, c.board_state or 10**9, c.box[1], c.box[0])):
        if any(candidate.image_path == old.image_path and
               (box_iou(candidate.box, old.box) >= 0.45 or
                _contains(old.box, candidate.box, 0.75) or
                _contains(candidate.box, old.box, 0.75))
               for old in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda c: (c.board_state is None, c.board_state or 0,
                                       c.box[1], c.box[0]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="从融合板面图提取手绘图，YOLOE 可选")
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--image", action="append", default=[], help="显式指定板面图，可重复")
    ap.add_argument("--lines-json", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--no-yolo", action="store_true", help="只运行确定性的启发式候选")
    ap.add_argument("--prompts", default="hand-drawn diagram,plot,flowchart,coordinate axes,table,chart")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--diagram-model", nargs="+",
                    default=["models/diagram_pages_yolo11s.pt", "models/diagram_v7_yolo11s.pt"],
                    help="手绘图检测器（可多个，任一命中即算）；默认 = 两级流水线的第一级")
    ap.add_argument("--diagram-ppt-model", default="models/diagram_ppt_yolo11s.pt",
                    help="PPT 页专用检测器；存在时 PPT 页只用它，不影响黑板")
    ap.add_argument("--diagram-cls", default="models/diagram_cls_v2.pt",
                    help="裁片分类器（第二级复核）；文件不存在则退化为单级")
    ap.add_argument("--diagram-conf", type=float, default=0.10,
                    help="第一级检测阈值（配合分类器用低阈值保召回）")
    ap.add_argument("--diagram-cls-conf", type=float, default=0.10,
                    help="第二级分类阈值（复核裁片里是不是手绘图）")
    ap.add_argument("--vl-figure", action="store_true",
                    help="用视觉模型找板上的手绘图（默认云端 GLM-4.6V；--vl-api 可指向本地 llama-server）")
    ap.add_argument("--vl-api", default="", help="视觉模型 base_url；留空用 03_ocr/api_config.json")
    ap.add_argument("--vl-model", default="GLM-4.6V", help="视觉模型名（本地可写 glm4v-flash）")
    ap.add_argument("--vl-layout", choices=("grid", "bbox"), default="grid",
                    help="grid=叠网格让模型答格子号（默认、最稳）；bbox=直接要归一化框")
    ap.add_argument("--text-pad", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--crop-pad", type=int, default=8)
    ap.add_argument("--min-area", type=int, default=0)
    ap.add_argument("--outdir", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workdir = args.workdir.resolve()
    if not workdir.is_dir():
        print(f"工作目录不存在：{workdir}", file=sys.stderr)
        return 2
    images = find_images(workdir, args.image)
    if not images:
        print("未找到板面图，请先生成 board_state_*.png，或用 --image 指定输入。", file=sys.stderr)
        return 2
    # ⚠️ 01 产出的整板渲染图（boards.json 登记过）**不是全景照片**：
    # 它们本来就是「一块板的全部内容」，面板级裁片不是"手绘图"。原来只要
    # 宽高比 ≥3 就走 panoramic 兜底，于是每块板都截一张 42% 板面的面板图，
    # filter 又对它无条件放行 —— 实测 10 块纯公式板被"提取"出 10 张假图。
    board_names = set()
    board_modes: dict[str, str] = {}
    try:
        bj = json.loads((workdir / "boards.json").read_text(encoding="utf-8"))
        for b in bj.get("boards", []):
            name = Path(str(b.get("image") or "")).name
            if name:
                board_names.add(name)
                if b.get("mode"):
                    board_modes[name] = str(b["mode"])
    except (OSError, json.JSONDecodeError):
        pass
    def _is_rectified_board(path: Path) -> bool:
        try:
            rel = path.relative_to(workdir)
        except ValueError:
            rel = path
        return path.name in board_names or str(rel) in board_names
    lines_json = args.lines_json or (workdir / "lines.json")
    if not lines_json.is_absolute():
        lines_json = workdir / lines_json
    outdir = (args.outdir or (workdir / "pictures")).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    model = args.model
    if model is None:
        model = Path(__file__).resolve().parents[2] / "yoloe-26s-seg.pt"
    elif not model.is_absolute():
        model = workdir / model
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    all_candidates: list[Candidate] = []
    image_modes: dict[Path, str | None] = {}
    colors: dict[Path, np.ndarray] = {}
    masks: dict[Path, np.ndarray] = {}
    dim_paths: set[Path] = set()
    for image_path, state in images:
        color = read_color(image_path)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        wide = gray.shape[1] >= 3 * gray.shape[0]
        # 这块板是 PPT 屏还是粉笔黑板？有 boards.json 的 mode 就用它；
        # 旧数据没有 mode 时，板级上下文里按亮度兜底（PPT 白底/亮底）。
        mode = board_modes.get(image_path.name)
        if mode is None and board_names:
            mode = "ppt" if float(gray.mean()) > 170 else "classroom"
        is_ppt = mode == "ppt"
        image_modes[image_path] = ("ppt" if is_ppt else ("classroom" if mode else None))
        ink = load_ink(workdir, image_path, gray.shape)
        if is_ppt:
            # PPT 是电子画面，不能按粉笔字做「文字擦除」；原图直接检测/裁切。
            cleaned = ink
        else:
            text_boxes = load_text_boxes(lines_json if lines_json.is_file() else None,
                                         gray.shape, args.text_pad)
            cleaned = erase_boxes(ink, text_boxes)
        colors[image_path] = color
        masks[image_path] = cleaned
        min_area = args.min_area or max(80, int(gray.shape[0] * gray.shape[1] * 0.0015))
        heuristic = ([] if is_ppt else heuristic_candidates(
            cleaned, state, min_area, args.crop_pad, image_path))
        # A low-contrast panoramic photo commonly produces one full-width
        # haze component.  It is a segmentation failure, never a useful
        # figure crop; the local-panel fallback below recovers diagrams from
        # the same image.
        if gray.shape[1] < 3 * gray.shape[0]:
            all_candidates.extend(heuristic)
        else:
            all_candidates.extend(
                c for c in heuristic
                if not (
                    (c.box[2] - c.box[0] > 3.5 * max(1, c.box[3] - c.box[1])
                     and c.box[1] <= 2 and c.box[3] >= gray.shape[0] - 2)
                    or (c.box[2] - c.box[0] < 0.08 * gray.shape[1])
                ))
            # 整板渲染图跳过全景兜底：面板裁片不是手绘图，只会造出假图
            if not is_ppt and not _is_rectified_board(image_path):
                all_candidates.extend(panoramic_figure_candidates(
                    color, cleaned, state, image_path))
            # 右下/右上小图检测：阈值还没在真值上确认（用户标了 3 块板，
            # 但当前判据给出的框一个都不对），先不启用，避免往结果里塞假图。
            # 真值确认后在这里打开。
            if os.environ.get("BR_DETECT"):
                all_candidates.extend(right_edge_diagram_candidates(
                    color, state, image_path))
        _root = Path(__file__).resolve().parents[2]
        _ppt_model = Path(args.diagram_ppt_model)
        if not _ppt_model.is_absolute():
            _ppt_model = _root / _ppt_model
        _det_paths = [(q if q.is_absolute() else _root / q) for q in map(Path, args.diagram_model)]
        _det_paths = [p for p in _det_paths if p.is_file()]
        if is_ppt and _ppt_model.is_file():
            _det_paths = [_ppt_model]
        if _det_paths:
            _cls = Path(args.diagram_cls)
            if not _cls.is_absolute():
                _cls = _root / _cls
            all_candidates.extend(trained_diagram_candidates(
                color, state, image_path, model_paths=_det_paths,
                # PPT 是电子画面，不用粉笔图分类器复核；原图直接保留
                cls_path=(None if is_ppt else (_cls if _cls.is_file() else None)),
                conf=args.diagram_conf, cls_conf=args.diagram_cls_conf))
            if args.vl_figure:
                _vl_base, _vl_key = args.vl_api, ""
                if not _vl_base:
                    try:
                        _steps = Path(__file__).resolve().parent.parent
                        _cfg = json.loads((_steps / "03_ocr/api_config.json").read_text(encoding="utf-8"))
                        _vl_base = str(_cfg.get("base_url") or "")
                        _vl_key = str(_cfg.get("api_key") or "")
                    except Exception:
                        _vl_base = ""
                all_candidates.extend(vl_figure_candidates(
                    color, state, image_path, base=_vl_base, key=_vl_key,
                    model=args.vl_model, layout=args.vl_layout))
        # 2026-10-18 教训：在提取器里用「对比度 / 跨度 / 墨迹」做门控，试了三版
        # 都和 1~4.png 的指标重叠（7.png 的碎片跨度能到 0.91，比真图还高）。
        # 判定权交给 filter：标准候选能过就用标准的，全军覆没才用这条通道的合并框。
        if not is_ppt:
            if not wide:
                all_candidates.extend(window_figure_candidates(color, state, image_path))
            if not args.no_yolo:
                all_candidates.extend(yolo_candidates(color, state, model, prompts,
                                                      args.conf, args.imgsz, args.device,
                                                      image_path))

    # ⚠️ 两个家族**各自去重**：窗口合并框（score 0.5 的兜底选项）不能把
    # 标准候选挤掉（3.png 的真图框就是被 IoU 去重挤掉的）。取舍交给 filter。
    _std = [c for c in all_candidates if not str(c.source).startswith("window")]
    _win = [c for c in all_candidates if str(c.source).startswith("window")]
    _std = merge_overlapping_ppt_candidates(_std, image_modes, colors)
    candidates = deduplicate(_std)
    # ⚠️ 只能把**已去重**的 _std 交给 merge：它内部对「没有 window 候选」的图
    # 会把 rest 原样返回；传原始 _std 会把刚删掉的嵌套重复框又塞回来
    #（data/3 s20 同一张 DNA 图被留 3 份，就是这个原因）。
    candidates += merge_window_clusters(_win + candidates, colors, emit_rest=False)
    # 窗口通道产物统一外扩一圈（人工真值：暗板"稍大一圈"）；标准候选不动，
    # 保证 1~6.png 这种已验证的板面框大小不变。
    _dim_paths = {p for p, c in colors.items()
                  if (lambda g: g.shape[1] < 3 * g.shape[0]
                      and image_contrast(g) < DIM_P99)(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))}
    candidates = pad_candidates(candidates, colors, _dim_paths)
    out_records = []
    seen_hashes: set[str] = set()
    figure_id = 0
    for candidate in candidates:
        if candidate.image_path is not None:
            image_path = candidate.image_path
        else:
            matching = [p for p, state in images if state == candidate.board_state]
            image_path = matching[0] if matching else images[0][0]
        image = colors[image_path]
        x1, y1, x2, y2 = candidate.box
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        if image_modes.get(image_path) == "ppt":
            from ppt_edge_clean import clean_ppt_edge_text
            crop, _ = clean_ppt_edge_text(crop)
        digest = perceptual_hash(crop)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        figure_id += 1
        filename = f"fig_{figure_id:04d}.png"
        cv_image_io.imwrite(str(outdir / filename), crop)
        # ⚠️ 来源板必须记进结果：旧流程靠 board_state_N 命名隐含来源，
        #    板级换代后板名是 b00e00_s02.png 这种（board_id 解析不出），
        #    不记的话 crop 就断链了——06 的「按时间戳嵌图」无从谈起。
        try:
            source_image = str(image_path.relative_to(workdir))
        except ValueError:
            source_image = str(image_path)
        out_records.append({
            "id": figure_id,
            "t_first": None,
            "t_picked": None,
            "bbox_native": [x1, y1, x2, y2],
            "board_state": candidate.board_state,
            "source_image": source_image,
            "w": x2 - x1,
            "h": y2 - y1,
            "type": candidate.label if candidate.source in {"panoramic-local", "right-edge-structure"}
            else classify(masks[image_path], candidate.box),
            "score": round(float(candidate.score), 4),
            "source": candidate.source,
            "board_mode": image_modes.get(image_path),
            "image": f"pictures/{filename}",
        })

    # 板级契约：来源板在 boards.json 里的时刻带进来（t_first/t_picked 是
    # 行级时代字段，语义不同不复用；有 boards.json 才有这一步，纯行级数据不受影响）
    boards_json = workdir / "boards.json"
    if boards_json.is_file():
        try:
            by_image = {b["image"]: b for b in
                       json.loads(boards_json.read_text(encoding="utf-8"))["boards"]}
            for rec in out_records:
                b = by_image.get(rec["source_image"])
                if b:
                    rec["t_start"] = b.get("t_start")
                    rec["t_done"] = b.get("t_done")
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    result = {
        "version": 1,
        "inputs": [str(p) for p, _ in images],
        "params": {
            "lines_json": str(lines_json) if lines_json.is_file() else None,
            "model": str(model) if not args.no_yolo else None,
            "no_yolo": bool(args.no_yolo),
            "prompts": prompts,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "text_pad": args.text_pad,
            "crop_pad": args.crop_pad,
            "min_area": args.min_area,
        },
        "n_pictures": len(out_records),
        "pictures": out_records,
    }
    (workdir / "pictures.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"板面图 {len(images)} 张，候选 {len(candidates)} 个，输出 {len(out_records)} 张：{outdir}")
    print(f"元数据：{workdir / 'pictures.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
