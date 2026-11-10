"""四边黑板框定位：柜体 ROI + LSD/Hough + 四角求交 + 时间平滑。

不训练模型：YOLOE 只提供柜体/板面 ROI；四条金属框线由传统直线检测得到。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class FrameQuad:
    quad: np.ndarray                 # 4x2, tl,tr,br,bl
    confidence: float
    visible_edges: list[str]         # top/bottom/left/right
    lines: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    h_lines: list[float] = field(default_factory=list)
    panels: list[np.ndarray] = field(default_factory=list)


def _line_params(p1, p2) -> tuple[float, float, float]:
    x1, y1 = p1
    x2, y2 = p2
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    n = float(np.hypot(a, b)) or 1.0
    return a / n, b / n, c / n


def _intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    d = a1 * b2 - a2 * b1
    if abs(d) < 1e-8:
        return None
    return np.array([(b1 * c2 - b2 * c1) / d,
                     (c1 * a2 - c2 * a1) / d], np.float32)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s = p.sum(1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]],
                    np.float32)


def _is_convex(q: np.ndarray) -> bool:
    n = len(q)
    signs = []
    for i in range(n):
        a, b, c = q[i], q[(i + 1) % n], q[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def pick_panel_rows(h_lines, hh: float, lo: float = 0.35, hi: float = 0.65,
                    max_overlap: float = 0.05) -> list[tuple[float, float]]:
    """从横边 y 坐标里挑出至多两块板面的 (上沿, 下沿)。

    板高须在柜体高的 [lo, hi] 之间。先用相邻横边，同级里高的优先；再允许**跳过一条**中间横边。
    板面里的长板书下划线或推拉板内沿会多出一条横线，只看相邻对，上板就永远拼不出来。
    data/2 右柜 80% 的帧因此只剩一块板（横边常见 0.03/0.24/0.49/0.94）。
    跳过的组合不许和已选板面重叠超过 ``max_overlap``·柜高；
    例如 (0.2, 0.78) 会吞掉下板一截，有 (0.2, 0.65) 时就不选它。
    """
    ys = sorted(h_lines)
    cand = []
    for i in range(len(ys)):
        for skip in (0, 1):
            j = i + 1 + skip
            if j < len(ys) and lo * hh <= ys[j] - ys[i] <= hi * hh:
                cand.append((skip, -(ys[j] - ys[i]), ys[i], ys[j]))
    rows: list[tuple[float, float]] = []
    for _, _, a, b in sorted(cand):
        if len(rows) >= 2:
            break
        if any(min(b, d) - max(a, c) > max_overlap * hh for c, d in rows):
            continue
        rows.append((a, b))
    return sorted(rows)


class FrameLocator:
    """单帧四边定位。ROI 为柜体框；输出四角四边形。"""

    def __init__(self, *, min_len_frac: float = 0.35,
                 angle_tol_deg: float = 25.0,
                 cluster_frac: float = 0.08):
        self.min_len_frac = min_len_frac
        self.angle_tol = np.deg2rad(angle_tol_deg)
        self.cluster_frac = cluster_frac
        self._lsd = cv2.createLineSegmentDetector()

    def _lines(self, gray, roi):
        segs = self._lsd.detect(gray)
        if segs is None or segs[0] is None:
            return []
        out = []
        x0, y0, x1, y1 = roi
        w, h = x1 - x0, y1 - y0
        for ln in segs[0].reshape(-1, 4):
            ax, ay, bx, by = map(float, ln)
            length = float(np.hypot(bx - ax, by - ay))
            if length < self.min_len_frac * min(w, h):
                continue
            ang = abs(np.arctan2(by - ay, bx - ax))
            horiz = min(ang, np.pi - ang)
            vert = abs(ang - np.pi / 2)
            if horiz > self.angle_tol and vert > self.angle_tol:
                continue
            out.append((ax + x0, ay + y0, bx + x0, by + y0, length,
                        'h' if horiz <= vert else 'v'))
        return out

    @staticmethod
    def _fit(segments):
        pts = []
        for ax, ay, bx, by, _l, _k in segments:
            pts.append([ax, ay])
            pts.append([bx, by])
        pts = np.asarray(pts, np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        return _line_params((x0, y0), (x0 + vx, y0 + vy)), float(
            sum(s[4] for s in segments))

    def detect(self, frame: np.ndarray, cabinet) -> FrameQuad | None:
        x0, y0, x1, y1 = [int(v) for v in cabinet]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
        if x1 - x0 < 80 or y1 - y0 < 60:
            return None
        roi = (x0, y0, x1, y1)
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        segs = self._lines(gray, roi)
        if not segs:
            return None
        w, h = x1 - x0, y1 - y0
        horiz = [s for s in segs if s[5] == 'h']
        vert = [s for s in segs if s[5] == 'v']

        def cluster(pick):
            groups = []
            for s in sorted(pick, key=lambda z: -z[4]):
                mid = ((s[0] + s[2]) / 2, (s[1] + s[3]) / 2)
                coord = mid[1] if s[5] == 'h' else mid[0]
                for g in groups:
                    gc = np.mean([(q[1] + q[3]) / 2 if q[5] == 'h'
                                  else (q[0] + q[2]) / 2 for q in g])
                    if abs(coord - gc) <= self.cluster_frac * (h if s[5] == 'h' else w):
                        g.append(s)
                        break
                else:
                    groups.append([s])
            return sorted(groups, key=lambda g: -sum(q[4] for q in g))

        hg, vg = cluster(horiz), cluster(vert)
        if not hg and not vg:
            return None
        # 1-D edge positions (line at ROI center)
        def line_at(group, axis):
            lp, _ = self._fit(group)
            a, b, c = lp
            if axis == 'h':
                y = -(a * (x0 + w / 2) + c) / b if abs(b) > 1e-8 else np.nan
                return lp, float(y)
            x = -(b * (y0 + h / 2) + c) / a if abs(a) > 1e-8 else np.nan
            return lp, float(x)

        hl = [line_at(g, 'h') for g in hg if g]
        vl = [line_at(g, 'v') for g in vg if g]
        top = min(hl, key=lambda z: z[1]) if hl else None
        bottom = max(hl, key=lambda z: z[1]) if hl else None
        left = right = None
        if len(vl) >= 2:
            left = min(vl, key=lambda z: z[1])
            right = max(vl, key=lambda z: z[1])
        elif len(vl) == 1:
            mid = x0 + (x1 - x0) / 2
            if vl[0][1] < mid:
                left = vl[0]
            else:
                right = vl[0]
        fallback_left = _line_params((x0, y0), (x0, y1))
        fallback_right = _line_params((x1, y0), (x1, y1))

        # 左右缺失时用柜体边兜底；上下缺失则判不完整
        visible = []
        if top:
            visible.append('top')
        if bottom:
            visible.append('bottom')
        if left:
            visible.append('left')
        if right:
            visible.append('right')
        if not top or not bottom:
            return None
        ltop = top[0]
        lbot = bottom[0]
        lleft = left[0] if left else fallback_left
        lleft2 = lleft
        lright = right[0] if right else fallback_right
        lright2 = lright
        tl = _intersect(ltop, lleft)
        tr = _intersect(ltop, lright)
        br = _intersect(lbot, lright2)
        bl = _intersect(lbot, lleft2)
        if any(p is None for p in (tl, tr, br, bl)):
            return None
        q = _order_quad(np.stack([tl, tr, br, bl]))
        if not _is_convex(q):
            return None
        area = abs(cv2.contourArea(q.astype(np.float32)))
        if area < 0.03 * (x1 - x0) * (y1 - y0):
            return None
        # 只要求上下边完整；左右允许贴画面边
        complete = 'top' in visible and 'bottom' in visible
        conf = 1.0 if complete else 0.4
        h_lines = sorted({round(float(y), 1) for _, y in hl})
        # 柜体内部板面：两条横边之间高度接近柜体的一半，最多取两块（见 pick_panel_rows）
        panels = []
        for a, b in pick_panel_rows(h_lines, y1 - y0):
            pa = _intersect(_line_params((0, a), (1, a)), lleft)
            pb = _intersect(_line_params((0, a), (1, a)), lright)
            pc = _intersect(_line_params((0, b), (1, b)), lright)
            pd = _intersect(_line_params((0, b), (1, b)), lleft)
            if any(p is None for p in (pa, pb, pc, pd)):
                continue
            panels.append(_order_quad(np.stack([pa, pb, pc, pd])))
        panels.sort(key=lambda q: float(q[:, 1].mean()))
        return FrameQuad(q, conf, visible,
                         {'top': top[0], 'bottom': bottom[0]},
                         h_lines, panels)


class FrameSmoother:
    """对四角做简单 EMA 平滑，短时缺帧保持上一结果。"""

    def __init__(self, alpha: float = 0.5, max_miss: int = 3):
        self.alpha = alpha
        self.max_miss = max_miss
        self.prev = None
        self.miss = 0

    def update(self, res: FrameQuad | None):
        if res is None:
            self.miss += 1
            if self.miss > self.max_miss:
                self.prev = None
            return self.prev
        self.miss = 0
        if self.prev is None:
            self.prev = res
            return res
        q = (1 - self.alpha) * self.prev.quad + self.alpha * res.quad
        self.prev = FrameQuad(q, res.confidence, res.visible_edges, res.lines,
                              res.h_lines, res.panels)
        return self.prev
