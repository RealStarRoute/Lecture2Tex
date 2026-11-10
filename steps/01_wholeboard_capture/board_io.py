"""板框数据读取与基础裁剪工具（最新选图流程共用）。"""
from __future__ import annotations

import bisect
import json
from pathlib import Path

import cv2


def load_boxes(path: Path) -> dict[str, list[tuple[float, tuple]]]:
    samples = json.loads(Path(path).read_text(encoding="utf-8"))["samples"]
    by: dict[str, list[tuple[float, tuple]]] = {}
    for s in samples:
        if s.get("complete") and s.get("box_xyxy"):
            by.setdefault(s["tag"], []).append((s["t"], s["box_xyxy"]))
    for rows in by.values():
        rows.sort()
    return by


def nearest_box(rows, t: float, tol: float):
    i = bisect.bisect_left([r[0] for r in rows], t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(rows):
            d = abs(rows[j][0] - t)
            if d <= tol and (best is None or d < best[0]):
                best = (d, rows[j][1])
    return best[1] if best else None


def crop_box(frame, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 40 or y1 - y0 < 20:
        return None
    return frame[y0:y1, x0:x1].copy()


def sharpness(crop) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                               cv2.CV_64F).var())


def stroke_ink(img, k: int = 15, thr: int = 35) -> float:
    """细笔画墨迹占比：白色顶帽只留比周围亮的细结构。

    亮像素占比（V>150 且低饱和）会把反光、话筒、白边都算成墨迹：data/2 一块
    空板挂着话筒是 0.10，和写满的板（0.11~0.15）分不开；顶帽后空板 0.047、满板 0.08~0.13，
    只剩板擦的空板 0.007。
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return float((th > thr).mean())
