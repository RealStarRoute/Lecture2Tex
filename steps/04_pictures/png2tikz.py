#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
png2tikz.py —— 把「白底黑墨」的二值手绘图矢量化成 TikZ 代码。

为什么要有这个
--------------
`steps/04_pictures/README.md`：DBNet 切的是「一行字」，手绘图被切成碎片。
图要按「图像」整块保留，下游才能出 `\\includegraphics` 或 `tikz`。
本脚本负责 tikz 这条路：笔画 → 细化 → 追踪 → 折线 → `\\draw`。

算法（纯 OpenCV + numpy，无额外依赖）
------------------------------------
1. Zhang-Suen 细化：笔画 → 1px 骨架（手写笔迹是"线"不是"面"，骨架化是对的；
   potrace 那类轮廓矢量化更适合填充块状图形，不适合粉笔笔迹）。
2. 笔画图追踪：骨架像素按 8 连通建图，端点(1邻)/交叉点(3+邻)之间走线，
   在交叉点断开 → 每条独立笔画变成一条点序列。
3. Douglas-Peucker 简化：点序列 → 折线顶点（epsilon 控制保真 vs 体积）。
4. 输出 TikZ：y 轴翻转（图像 y 向下，TikZ y 向上），按 `--width` 归一坐标。

用法
----
    python png2tikz.py 图.png -o 图.tikz            # 输出 \\draw 语句流
    python png2tikz.py 图.png -o 图.tikz --width 12  # 坐标归一到 12cm 宽
    python png2tikz.py 图.png --preview 预览.png      # 同时落一张矢量回放图（自检用）

参数
----
--eps 简化容差（像素，越大越省体积越失真），默认 1.5
--min-len 丢弃比这短的骨架段（像素），默认 4，去掉噪点
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------- Zhang-Suen
def zhang_suen(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen 细化。输入/输出都是 0/1 uint8 数组（1=笔画）。"""
    img = (img > 0).astype(np.uint8)
    changed = True
    P = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    while changed:
        changed = False
        for step in (0, 1):
            pts = []
            # 邻域用切片拼，避免逐像素 Python 循环读 8 邻居（快 ~10×）
            p0 = np.roll(img, 1, 0); p1 = np.roll(np.roll(img, 1, 0), -1, 1)
            p2 = np.roll(img, -1, 1); p3 = np.roll(np.roll(img, -1, 0), -1, 1)
            p4 = np.roll(img, -1, 0); p5 = np.roll(np.roll(img, -1, 0), 1, 1)
            p6 = np.roll(img, 1, 1); p7 = np.roll(np.roll(img, 1, 0), 1, 1)
            nb = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7
            # A(P1)：0→1 跳变次数
            seq = [p0, p1, p2, p3, p4, p5, p6, p7, p0]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8)
                    for i in range(8))
            B = nb
            if step == 0:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & (p0 * p2 * p4 == 0) & (p2 * p4 * p6 == 0))
            else:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & (p0 * p2 * p6 == 0) & (p0 * p4 * p6 == 0))
            pts = np.argwhere(cond)
            if len(pts):
                img[pts[:, 0], pts[:, 1]] = 0
                changed = True
    return img


# ---------------------------------------------------------------- 笔画追踪
def trace_strokes(skel: np.ndarray, min_len: int = 4) -> list[list[tuple[int, int]]]:
    """骨架 → 独立笔画（点序列）。在交叉点断开。"""
    h, w = skel.shape
    pts = {(int(y), int(x)) for y, x in np.argwhere(skel > 0)}
    if not pts:
        return []
    # 邻居计数
    def neighbors(p):
        y, x = p
        return [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if (dy or dx) and (y + dy, x + dx) in pts]
    deg = {p: len(neighbors(p)) for p in pts}
    nodes = {p for p, d in deg.items() if d != 2}      # 端点+交叉点
    visited = set()
    strokes: list[list[tuple[int, int]]] = []

    def walk(start, first):
        """沿 first 方向从 start 走到端点/交叉点。"""
        path = [start, first]
        visited.add(first)
        cur, prev = first, start
        while True:
            nxt = [n for n in neighbors(cur) if n != prev and n not in visited]
            if not nxt:
                break
            n = nxt[0]
            if deg[n] != 2 and n != start:             # 到达节点
                break
            path.append(n); visited.add(n); prev, cur = cur, n
            if n == start:                              # 闭环
                break
        return path

    # 1) 从端点/交叉点出发
    for n in sorted(nodes):
        for m in neighbors(n):
            if m not in visited and deg[m] <= 2:
                s = walk(n, m)
                if len(s) >= 2:
                    strokes.append(s)
    # 2) 剩下的纯环（无端点）
    for p in sorted(pts):
        if p not in visited:
            visited.add(p)
            nb = [n for n in neighbors(p) if n not in visited]
            if nb:
                s = walk(p, nb[0])
                if len(s) >= 2:
                    strokes.append(s)
    return [s for s in strokes if len(s) >= min_len]


# ---------------------------------------------------------------- 简化
def rdp(points: list[tuple[int, int]], eps: float) -> list[tuple[int, int]]:
    """Douglas-Peucker。点少于 3 直接返回。"""
    if len(points) < 3:
        return points
    pts = np.array(points, dtype=float)
    a, b = pts[0], pts[-1]
    # numpy 2.x 起移除了 2D 向量的 np.cross，手写叉积
    d = np.abs((b[0]-a[0])*(pts[:,1]-a[1]) - (b[1]-a[1])*(pts[:,0]-a[0])) \
        / (np.linalg.norm(b - a) + 1e-9)
    i = int(d.argmax())
    if d[i] > eps:
        left = rdp(points[: i + 1], eps)
        right = rdp(points[i:], eps)
        return left[:-1] + right
    return [points[0], points[-1]]


# ---------------------------------------------------------------- 轮廓填充
def contour_fill(img: np.ndarray, width_cm: float | None = None, eps: float = 1.2):
    """轮廓填充模式：直接矢量化笔画的外轮廓并填充。

    为什么需要它：中心线+描边会丢掉笔画的宽度变化和交叉点的圆头
    （交叉处骨架会分叉，描边在交叉点画不准）；粉笔字笔画粗细不匀，
    轮廓填充把宽度信息原样保留。实测对粗笔画（>5px）覆盖率显著更高。
    """
    ink = (img < 128).astype(np.uint8)
    if ink.sum() == 0:
        return [], {"strokes": 0, "vertices": 0}
    h, w = ink.shape
    scale = (width_cm / w) if width_cm else 1.0
    cnts, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier = hier[0] if hier is not None else []
    # 分组：外轮廓 + 它的洞
    outers = [i for i in range(len(cnts)) if hier[i][3] == -1]
    lines = []
    nvert = 0
    for oi in outers:
        outer = cv2.approxPolyDP(cnts[oi], eps, True)
        if cv2.contourArea(outer) < 6:
            continue
        subs = [cv2.approxPolyDP(cnts[ci], eps, True)
                for ci in range(len(cnts)) if hier[ci][3] == oi]
        subs = [s for s in subs if cv2.contourArea(s) > 4]
        def fmt(c):
            pts = [(round(p[0][0] * scale, 3), round((h - p[0][1]) * scale, 3))
                   for p in c]
            return " -- ".join(f"({x},{y})" for x, y in pts)
        path = fmt(outer) + " -- cycle"
        for s in subs:
            path += " " + fmt(s) + " -- cycle"
        nvert += len(outer) + sum(len(s) for s in subs)
        lines.append(f"\\path[fill=black, even odd rule] {path};")
    return lines, {"strokes": len(lines), "vertices": nvert}
def to_tikz(img: np.ndarray, width_cm: float | None = None, eps: float = 1.5,
            min_len: int = 4, preview: str | None = None):
    """二值图（黑=墨）→ (tikz 语句列表, 元信息)。"""
    ink = (img < 128).astype(np.uint8)
    if ink.sum() == 0:
        return [], {"strokes": 0, "vertices": 0}
    skel = zhang_suen(ink)
    strokes = trace_strokes(skel, min_len)
    strokes = [rdp(s, eps) for s in strokes]

    h, w = skel.shape
    scale = (width_cm / w) if width_cm else 1.0
    # ── 自适应线宽：参考笔画厚度 = 2×墨迹面积/骨架长度 ──
    # 比骨架长就是厚；线宽必须匹配厚度，否则矢量版会"变瘦"（实测差 3 倍时覆盖率掉到 18%）
    skel_len = max(int(skel.sum()), 1)
    # 平均笔画厚度 = 墨迹面积 / 骨架长度（骨架是中心线，面积 = 厚 × 长）
    thickness_px = ink.sum() / skel_len
    if width_cm:
        lw_cm = thickness_px / (w / width_cm)
        lw_pt = lw_cm * 72.0 / 2.54
    else:
        lw_pt = thickness_px          # 未归一时坐标=px，线宽也用 px
    lw_pt = max(min(lw_pt, 8.0), 0.2)  # 钳到合理范围
    lines = []
    nvert = 0
    prev = None
    canvas = np.full((h, w), 255, np.uint8) if preview else None
    lw_px = thickness_px
    for s in strokes:
        coords = [(round(x * scale, 3), round((h - y) * scale, 3)) for y, x in s]
        nvert += len(coords)
        cc = [coords[0]]
        for c in coords[1:]:
            if c != cc[-1]:
                cc.append(c)
        if len(cc) < 2:
            continue
        seg = " -- ".join(f"({x},{y})" for x, y in cc)
        lines.append(f"\\draw {seg};")
        if canvas is not None:
            pts = np.array(s, np.int32)[:, ::-1]
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, 0, max(1, int(round(lw_px))))
    if preview and canvas is not None:
        cv2.imwrite(preview, canvas)
    return lines, {"strokes": len(lines), "vertices": nvert,
                   "skeleton_px": skel_len, "line_width_pt": round(lw_pt, 3),
                   "stroke_thickness_px": round(thickness_px, 2)}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="二值手绘图 → TikZ")
    ap.add_argument("image")
    ap.add_argument("-o", "--out", help="输出 .tikz 路径")
    ap.add_argument("--mode", choices=["strokes", "contour"], default="strokes",
                    help="strokes=中心线+描边（细笔画/线条图）；"
                         "contour=轮廓填充（粗笔画/手写体，保宽度变化）")
    ap.add_argument("--width", type=float, default=12.0,
                    help="归一宽度(cm)，默认 12。⚠️ TikZ 无单位坐标按 cm 解释，"
                         "超过 16383.9999pt(≈575cm) 会 Dimension too large，"
                         "所以必须归一，不要用原始像素")
    ap.add_argument("--eps", type=float, default=1.5)
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--preview", help="回放预览图（自检矢量化是否丢笔画）")
    a = ap.parse_args()

    img = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"读不到 {a.image}", file=sys.stderr)
        return 1
    if a.mode == "contour":
        lines, info = contour_fill(img, a.width, a.eps)
    else:
        lines, info = to_tikz(img, a.width, a.eps, a.min_len, a.preview)
    lw = info.get("line_width_pt", 0.6)
    body = "% 由 png2tikz.py 生成\n"
    if a.mode == "strokes":
        body += f"% 笔画厚度自适应线宽: {lw}pt（实测参考笔画 ~{info.get('stroke_thickness_px','?')}px）\n"
    else:
        body += "% 轮廓填充模式（保留笔画宽度变化）\n"
    body += "\\begin{tikzpicture}\n"
    if a.mode == "strokes":
        body += f"  \\begin{{scope}}[line width={lw}pt, line cap=round, line join=round]\n"
        body += "\n".join(f"    {l}" for l in lines) + "\n  \\end{scope}\n"
    else:
        body += "\n".join(f"    {l}" for l in lines) + "\n"
    body += "\\end{tikzpicture}\n"
    if a.out:
        Path(a.out).write_text(body, encoding="utf-8")
        print(f"  ✅ {a.out}  笔画 {info['strokes']}  顶点 {info['vertices']}  "
              f"{len(body)/1024:.1f} KB")
    else:
        print(body)
    if a.preview:
        print(f"  回放预览 → {a.preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
