#!/usr/bin/env python
"""① 整板采集 v2：先粗扫、后精修（scan → paginate → render）。

旧主线（capture.py）逐帧跑检测器、逐帧跟踪板框/累积/判事件：2 小时课 ~1.5 万帧 × 120ms。
这里换个问法——不问「这一帧里板在哪、发生了什么」，而问「整节课里每块板面有过哪几页、
每页最后一次看清是什么时候」：

1. **校准**（十来帧）：检测器只在全片抽样帧上跑，学出板面颜色和大致位置（ROI）。
2. **粗扫**（1 fps、960 宽、分段并行解码）：每帧几毫秒——按颜色分出 板面 / 粉笔 / 遮挡，
   行剖面切出每块板（几块、什么形状、推拉到哪，都从画面直接读），全帧压成 240 宽的
   墨迹/遮挡网格。整节课变成几百 MB 的小数组。
3. **分页**（只在小数组上算）：每块板的墨迹大面积消失 = 擦板，擦之前 = 一页；
   板被推走/换位后按内容认回原页。
4. **精修**（每页只取几帧原图）：每个像素取「擦板前最后一次没被挡住」的画面。
   机位固定 → 不配准、不多帧平均，不糊。

    python boardscan.py data/2/2.mp4 --outdir data/2_v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

WS = 960          # 粗扫分辨率（宽）
GRID = 4          # 网格：WS/GRID = 240 宽
SEP = 0.80        # 一行/列里非板面比例 ≥ 它 = 分隔（横梁/边框）
TOPHAT_K = 13
OCC_OPEN = 17        # 遮挡开运算核（粗扫分辨率）
INK_THR = 18
EDGE_SEGS = 8


# ───────────────────────────────────────────────────────────── 1. 校准
def calibrate(video: str, det, k: int = 12) -> dict:
    """检测器在 k 帧上投票 → 板面颜色（Lab 中位数/MAD）+ ROI 矩形（原图坐标）。"""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    for i in range(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / k))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    H, W = frames[0].shape[:2]
    votes = np.zeros((H, W), np.int32)
    pix = []
    for f in frames:
        m = np.zeros((H, W), bool)
        per = np.zeros((H, W), bool)
        for b in det.detect(f):
            if b.is_board:
                m |= b.mask
            elif b.label == "person":
                per |= b.mask
        votes += m
        m &= ~(cv2.dilate(per.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        sel = lab[m & (th < 12)]
        if len(sel):
            pix.append(sel[::40])
    if not pix:
        raise SystemExit("校准失败：抽样帧里没检出板面")
    P = np.concatenate(pix).astype(np.float32)
    med = np.median(P, 0)
    mad = np.median(np.abs(P - med), 0) * 1.4826
    nlab, _, st, _ = cv2.connectedComponentsWithStats((votes >= 2).astype(np.uint8))
    rois = []
    for i in range(1, nlab):
        x, y, w, h, a = st[i]
        if a > 0.02 * H * W:
            rois.append([int(x), int(y), int(x + w), int(y + h)])
    rois.sort()
    return {"med": med.tolist(), "mad": mad.tolist(), "rois": rois, "size": [W, H],
            "fps": fps, "n_frames": n}


# ───────────────────────────────────────────────────────────── 2. 粗扫
class Feat:
    """一帧的粗扫特征提取器（无状态，可多线程）。"""

    def __init__(self, cal: dict, det=None):
        self.det = det
        self._lock = threading.Lock()
        W, H = cal["size"]
        self.s = WS / W
        self.hs = int(round(H * self.s))
        self.med = np.array(cal["med"], np.float32)
        self.mad = np.maximum(np.array(cal["mad"], np.float32), [8, 3, 3])
        pad = 12                                   # 检测器的框常切掉板的上下沿
        self.rois = [[max(0, int(round(r[0] * self.s))), max(0, int(round(r[1] * self.s)) - pad),
                      min(WS, int(round(r[2] * self.s))), min(self.hs, int(round(r[3] * self.s)) + pad)]
                     for r in cal["rois"]]
        self.gh, self.gw = self.hs // GRID, WS // GRID
        self.k_th = np.ones((TOPHAT_K, TOPHAT_K), np.uint8)
        # 「非板面颜色的大块」= 遮挡物。开运算核要比最粗的粉笔笔画大：data/5 的黄粉笔在
        # 960 宽下 5~8px，9×9 去不掉，整片字被当成遮挡、再被填成底色抹掉
        self.k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OCC_OPEN, OCC_OPEN))
        self.k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def masks(self, frame: np.ndarray):
        small = cv2.resize(frame, (WS, self.hs), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
        d = np.abs(lab - self.med)
        board = ((d[..., 1] < 3.5 * self.mad[1]) & (d[..., 2] < 3.5 * self.mad[2])
                 & (d[..., 0] < 3 * self.mad[0]))
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.k_th)
        nb = (~board).astype(np.uint8)
        blob = cv2.morphologyEx(nb, cv2.MORPH_OPEN, self.k_occ)
        return small, board, th > INK_THR, blob > 0, g

    def person(self, small: np.ndarray) -> np.ndarray:
        """检测器给的人形掩码（粗扫分辨率，外扩一圈）。颜色判不出穿得和板一个颜色的人
        （data/5 灰板 + 深灰西装：人被当成「没字的板面」→ 字被挡 = 被擦，提前翻页）。"""
        m = np.zeros(small.shape[:2], bool)
        if self.det is None:
            return m
        with self._lock:                       # 检测器（GPU）不并发；解码/特征在各线程里
            dets = self.det.detect(small)
        for b in dets:
            if b.label == "person" and b.mask is not None:
                m |= b.mask
        return cv2.dilate(m.astype(np.uint8), self.k_pad) > 0

    def __call__(self, frame: np.ndarray) -> dict:
        small, board, ink, blob, g = self.masks(frame)
        blob = blob | self.person(small)
        nb = ~board
        sy = np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3))
        prof = []
        for x0, y0, x1, y1 in self.rois:
            sub = nb[y0:y1, x0:x1]
            # 横边剖面：每行纵向梯度在各列上的**中位数**。文字的边稀疏 → 0；贯穿全宽的
            # 板边哪怕只是一道暗沿也 > 0（data/2 实测噪声 4~9、板边 ≥ 100）；人挡不到
            # 一半宽度时不受影响。
            # 宽度分 8 段各取中位数，再取第 3 小的：要 ≥6/8 的宽度上都有这条边。人最多挡
            # 两段；老师画的下划线到不了这个跨度（data/2 右下板一条跨半块板的横线曾被当成板边）。
            sub_e = sy[y0:y1, x0:x1]
            sw = sub_e.shape[1] // EDGE_SEGS
            seg = np.median(sub_e[:, :sw * EDGE_SEGS].reshape(sub_e.shape[0], EDGE_SEGS, sw), axis=2)
            edge = np.minimum(np.partition(seg, 2, axis=1)[:, 2] / 2, 255).astype(np.uint8)
            prof.append((sub.mean(1).astype(np.float32), sub.mean(0).astype(np.float32), edge))
        H4, W4 = self.gh * GRID, self.gw * GRID

        def pool(m):
            return m[:H4, :W4].reshape(self.gh, GRID, self.gw, GRID).sum((1, 3)).astype(np.uint8)
        # 墨迹 = 亮的细笔画（话筒等暗的固定物不算）
        return {"prof": prof, "ink": pool(ink & ~blob), "occ": pool(blob), "nb": pool(nb)}


def scan(video: str, cal: dict, sample_s: float = 1.0, workers: int = 4, det=None) -> dict:
    """分段并行解码，每 sample_s 秒取一帧算特征。返回按时间排序的数组。"""
    fps, n = cal["fps"], cal["n_frames"]
    step = max(1, int(round(sample_s * fps)))
    n_samp = n // step
    feat = Feat(cal, det)
    bounds = [(n_samp * k) // workers for k in range(workers)] + [n_samp]
    warm = int(round(2.0 * fps))

    def work(k: int):
        j0, j1 = bounds[k], bounds[k + 1]
        cap = cv2.VideoCapture(video)
        idx = max(0, j0 * step - warm)
        if idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        out = []
        while True:
            j, r = divmod(idx, step)
            if j >= j1:
                break
            if r or j < j0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            out.append((idx / fps, feat(fr)))
            idx += 1
        cap.release()
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(work, range(workers)))
    rows = [x for p in parts for x in p]
    T = np.array([t for t, _ in rows], np.float32)
    return {
        "t": T,
        "ink": np.stack([f["ink"] for _, f in rows]),
        "occ": np.stack([f["occ"] for _, f in rows]),
        "nb": np.stack([f["nb"] for _, f in rows]),
        "rowp": [np.stack([f["prof"][i][0] for _, f in rows]) for i in range(len(feat.rois))],
        "colp": [np.stack([f["prof"][i][1] for _, f in rows]) for i in range(len(feat.rois))],
        "edge": [np.stack([f["prof"][i][2] for _, f in rows]) for i in range(len(feat.rois))],
    }


def save_scan(path: Path, cal: dict, sc: dict) -> None:
    d = {"t": sc["t"], "ink": sc["ink"], "occ": sc["occ"], "nb": sc["nb"]}
    for i, (r, c, sp) in enumerate(zip(sc["rowp"], sc["colp"], sc["edge"])):
        d[f"rowp{i}"], d[f"colp{i}"], d[f"edge{i}"] = r, c, sp
    np.savez_compressed(path, cal=json.dumps(cal), **d)


def load_scan(path: Path) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=False)
    cal = json.loads(str(z["cal"]))
    k = len(cal["rois"])
    return cal, {"t": z["t"], "ink": z["ink"], "occ": z["occ"], "nb": z["nb"],
                 "rowp": [z[f"rowp{i}"] for i in range(k)],
                 "colp": [z[f"colp{i}"] for i in range(k)],
                 "edge": [z[f"edge{i}"] for i in range(k)]}


# ───────────────────────────────────────────────────────────── 3a. 布局分段
EDGE_THR = 20      # 横边剖面（已 /2）≥ 它 = 板边/横梁
PERSIST_S = 15     # 一条线要在前后这么多秒里 ≥60% 的时间都在
MERGE_GAP_S = 40   # 相邻同布局的段，间隔不超过它就并起来
SETTLE = 20        # 换布局后线集合连续这么多个采样不变才算稳定
MIN_EPOCH_S = 8    # 布局稳定至少这么久才算一段（推拉过程中的过渡帧丢掉）
MIN_BAND = 0.12    # 一块板至少占 ROI 高度的比例
BAND_NB_MAX = 0.5  # 板带内部非板面比例的中位数上限（露出来的墙不是板）


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """布尔向量里 True 的连续段 [a, b)。"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _medfilt_t(a: np.ndarray, k: int) -> np.ndarray:
    """沿时间（第 0 轴）的滑动中值。"""
    pad = k // 2
    ap = np.pad(a, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(ap, k, axis=0)
    return np.median(win, axis=-1)


def _sep_lines(e: np.ndarray) -> list[tuple[int, int]]:
    """一条横边剖面 → 分隔线 [a, b) 列表（相距 ≤3 行的并成一条）。"""
    out: list[list[int]] = []
    for a, b in _runs(e >= EDGE_THR):
        if out and a - out[-1][1] <= 3:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _match(line: float, pool, tol: float = 3.5) -> bool:
    return any(abs(line - x) <= tol for x in pool)


def layout_epochs(edge: np.ndarray, rowp: np.ndarray, t: np.ndarray) -> list[dict]:
    """把一个 ROI 的时间轴切成「布局不变」的段，每段给出各板的行范围 [y0, y1)。

    变化点：比较每个时刻**前** PERSIST_S 秒与**后** PERSIST_S 秒各自稳定存在的线——
    有线消失且有线出现、或一次变 ≥2 条 = 推拉；只多一条（老师画的长横线）或只少一条
    （被人/讲台挡住）不算。段内只认整段 ≥70% 时间都在的线；板 = 相邻分隔线之间、
    内部是板面颜色的带。
    """
    n, H = edge.shape
    w = PERSIST_S
    on = (edge >= EDGE_THR).astype(np.float32)
    cs = np.concatenate([np.zeros((1, H), np.float32), np.cumsum(on, axis=0)])

    def lines_in(i0: int, i1: int, frac: float) -> list[tuple[int, int]]:
        i0, i1 = max(0, i0), min(n, i1)
        if i1 <= i0:
            return []
        return _sep_lines(((cs[i1] - cs[i0]) / (i1 - i0) >= frac).astype(np.uint8) * EDGE_THR)

    cp = np.zeros(n, bool)
    for i in range(w, n - w):
        before = [(a + b) / 2 for a, b in lines_in(i - w, i, 0.6)]
        after = [(a + b) / 2 for a, b in lines_in(i, i + w, 0.6)]
        lost = sum(not _match(x, after) for x in before)
        new = sum(not _match(x, before) for x in after)
        cp[i] = (lost >= 1 and new >= 1) or lost >= 2 or new >= 2
    def bands_of(i0: int, i1: int, lines) -> list[tuple[int, int]]:
        nbm = np.median(rowp[i0:i1], axis=0)
        cuts = [(0, 0)] + list(lines) + [(H, H)]
        return [(int(a), int(b)) for (_, a), (b, _) in zip(cuts[:-1], cuts[1:])
                if b - a >= MIN_BAND * H and np.median(nbm[a:b]) < BAND_NB_MAX]

    # 相容的相邻段并起来（线集合之间没有「既少又多」的差别：只是粉笔线来去/边被挡住），
    # 并在整段上按多数时间重新定线
    segs: list[list[int]] = []
    for i0, i1 in _runs(~cp):
        if t[i1 - 1] - t[i0] < MIN_EPOCH_S:
            continue
        cur = [(a + b) / 2 for a, b in lines_in(i0, i1, 0.7)]
        if segs:
            p0, p1 = segs[-1]
            prev = [(a + b) / 2 for a, b in lines_in(p0, p1, 0.7)]
            lost = sum(not _match(x, cur) for x in prev)
            new = sum(not _match(x, prev) for x in cur)
            if not (lost >= 1 and new >= 1) and t[i0] - t[p1 - 1] <= MERGE_GAP_S:
                segs[-1][1] = i1
                continue
        segs.append([i0, i1])
    epochs = []
    for i0, i1 in segs:
        epochs.append({"i0": int(i0), "i1": int(i1), "t0": float(t[i0]), "t1": float(t[i1 - 1]),
                       "bands": bands_of(i0, i1, lines_in(i0, i1, 0.5))})

    # 粉笔线：两条紧贴的带合起来正好是这个 ROI 里长期出现的「干净」板高 → 中间那条不是板边
    clean: dict[int, float] = {}
    for e in epochs:
        bs = e["bands"]
        for k, (a, b) in enumerate(bs):
            touch = (k > 0 and a - bs[k - 1][1] <= 2) or (k + 1 < len(bs) and bs[k + 1][0] - b <= 2)
            if not touch:
                clean[b - a] = clean.get(b - a, 0.0) + e["t1"] - e["t0"]
    total = sum(e["t1"] - e["t0"] for e in epochs) or 1.0

    def is_clean_height(h: int) -> bool:
        return sum(d for hh, d in clean.items() if abs(hh - h) <= 3) >= 0.1 * total

    for e in epochs:
        bs, k = list(e["bands"]), 0
        while k + 1 < len(bs):
            (a, b), (c, d) = bs[k], bs[k + 1]
            if c - b <= 2 and is_clean_height(d - a) and not is_clean_height(b - a):
                bs[k:k + 2] = [(a, d)]
            else:
                k += 1
        e["bands"] = bs
    return epochs


# ───────────────────────────────────────────────────────────── 3b. 分页
INK_ON = 2          # 一格（GRID×GRID 像素）里墨迹像素 ≥ 它 = 有字
INK_STRONG = 4      # ≥ 它 = 明显有字（分页的滞回上沿）
OCC_ON = 3          # 一格里遮挡像素 ≥ 它 = 被挡（再外扩一格）
CONFIRM = 3         # 一格要连续这么多次「看清」同一状态才改
ERASE_WINDOW = 20   # 采样：一次擦除在这么长的窗口里累计
ERASE_PART = 0.12   # 窗口里擦掉的格数 ≥ 当前页峰值的这个比例 = 一次擦除（擦一半也算）
ERASE_MIN_CELLS = 60
ERASE_QUIET = 0.03  # 窗口累计擦除 < 峰值的这个比例 = 安静（没在擦）
MIN_PAGE_CELLS = 40 # 一页至少这么多格有字，否则当空板


def slots_of(cal: dict, sc: dict) -> list[dict]:
    """每个 ROI 的每个布局段里的每块板 → 一个「板位」：网格坐标矩形 + 采样下标范围。"""
    feat = Feat(cal)
    out = []
    for r, (x0, y0, x1, y1) in enumerate(feat.rois):
        for e in layout_epochs(sc["edge"][r], sc["rowp"][r], sc["t"]):
            # 左右边框：段内非板面比例高的列裁掉
            cm = np.median(sc["colp"][r][e["i0"]:e["i1"]], axis=0)
            runs = [(a, b) for a, b in _runs(cm < 0.6) if b - a >= 0.3 * len(cm)]
            ca, cb = max(runs, key=lambda ab: ab[1] - ab[0]) if runs else (0, len(cm))
            for k, (a, b) in enumerate(e["bands"]):
                out.append({"roi": r, "band": k, "i0": e["i0"], "i1": e["i1"],
                            "rect": [x0 + ca, y0 + a, x0 + cb, y0 + b]})     # 960 坐标
    return out


def paginate_slot(slot: dict, sc: dict) -> list[dict]:
    """一个板位（布局不变的一段时间里的一块板）→ 若干快照。

    宁多勿漏：只要有明显一批字被擦掉（整板擦或擦一半都算），就在擦之前、板上字最多的
    那一刻出一张快照。快照之间谁是谁的子集交给 dedup 判断。
    """
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    raw = sc["ink"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1]
    # 滞回：有明显的字（≥INK_STRONG 像素）才算「写上了」，几乎没有墨迹才算「空了」；
    # 淡笔画在压缩噪声下时有时无，夹在中间的不改状态
    ink, blank = raw >= INK_STRONG, raw <= 1
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    k3 = np.ones((3, 3), np.uint8)
    n = len(t)
    shape = ink.shape[1:]
    state = np.zeros(shape, bool)
    run_on = np.zeros(shape, np.int16)
    run_off = np.zeros(shape, np.int16)
    states = np.zeros((n,) + shape, bool)
    cur = np.zeros(n, np.int32)
    removed = np.zeros(n, np.int32)                # 这一步被确认擦掉的格数
    for i in range(n):
        vis = ~(cv2.dilate(occ[i].astype(np.uint8), k3) > 0)
        on, off = vis & ink[i], vis & blank[i]
        run_on = np.where(on, run_on + 1, np.where(off, 0, run_on))
        run_off = np.where(off, run_off + 1, np.where(on, 0, run_off))
        new = np.where(run_on >= CONFIRM, True, np.where(run_off >= CONFIRM, False, state))
        removed[i] = int((state & ~new).sum())
        state = new
        states[i] = state
        cur[i] = int(state.sum())

    pages = []

    def snap(j: int, i_from: int, cause: str) -> None:
        if cur[j] >= MIN_PAGE_CELLS:
            pages.append({"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                          "i0": slot["i0"] + i_from, "i1": slot["i0"] + j,
                          "t0": float(t[i_from]), "t1": float(t[j]),
                          "cells": int(cur[j]), "cause": cause, "grid": states[j].copy()})

    w = ERASE_WINDOW
    rem = np.convolve(removed, np.ones(w, np.int32))[:n]      # 最近 w 个采样里被擦掉的格数
    last = 0
    i = 0
    while i < n:
        peak = int(cur[last:i + 1].max())
        quiet = max(ERASE_MIN_CELLS // 3, ERASE_QUIET * peak)  # 低于它 = 只是噪声在闪
        if rem[i] >= max(ERASE_MIN_CELLS, ERASE_PART * peak):
            # 这次擦除从哪开始：往回找窗口累计还在噪声水平的最后时刻
            s0 = i
            while s0 > last and s0 > i - 2 * w and rem[s0 - 1] > quiet:
                s0 -= 1
            lo, hi = last, max(last + 1, s0 - w + 1)
            j = lo + int(np.argmax(cur[lo:hi]))                 # 擦之前字最多的那一刻
            snap(j, last, "erase")
            # 等这次擦除结束（窗口累计回到噪声水平）再开始找下一次
            k = i
            while k < n and rem[k] > quiet:
                k += 1
            last = min(k, n - 1)
            i = k
        else:
            i += 1
    if last < n - 1:
        j = last + int(np.argmax(cur[last:]))
        snap(j, last, "end")
        if (j < n - 1 and cur[-1] >= MIN_PAGE_CELLS
                and not np.array_equal(states[j], states[n - 1])):
            snap(n - 1, last, "end")                             # 结尾的状态和字最多时不同，也留一张
    return pages


def paginate(cal: dict, sc: dict) -> list[dict]:
    pages = []
    for slot in slots_of(cal, sc):
        pages += paginate_slot(slot, sc)
    pages.sort(key=lambda p: (p["roi"], p["t1"], p["band"]))
    return pages


# ───────────────────────────────────────────────────────────── 3c. 去重
MAX_LOST = 0.05      # A 的笔画像素至多这么大比例不在 B 里 = A ⊆ B
LOW_SEEN = 0.6       # 看清的像素不到这个比例 = 低可见度页
LOW_SEEN_MAX_LOST = 0.2
EARLIER_MARGIN = 0.05  # 更早的页要吞掉更晚的页，B 多出来的至少要比 A 多出来的多这么多
LOST_STRIPS = 8
STROKE_BORDER = 18
MIN_STROKE_FRAC = 0.004   # 一页的笔画像素至少占这么大比例，否则当空板


def strokes(img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """原分辨率图 → 粉笔笔画掩码（亮的细结构；话筒/板擦这类暗的或成块的不算）。

    valid：精修时至少有一帧看清过的像素。一直被人挡着的地方不算——人身上的亮边会被
    当成笔画，让「这页是不是那页的子集」判不准。四周一圈板框也不算。
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(img.shape[1] / 60)) | 1)
    m = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8)) > 35
    b = STROKE_BORDER
    m[:b] = m[-b:] = False
    m[:, :b] = m[:, -b:] = False
    if valid is not None:
        m &= cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return m


def lost_frac(sa: np.ndarray, sb: np.ndarray, dx: int = 0) -> float:
    """a 的笔画有多大比例**不在** b 里（0 = a ⊆ b）。

    机位固定、都是原分辨率裁图：同一块板在两张图里只差一个纵向位移（板被推走/被遮住
    一部分），横向位移 dx 由两张图的裁框给定。先在 1/4 分辨率上搜纵向位移，再在原分辨率
    ±4px 内细化；a 的笔画落在 b 画面外的算丢。
    """
    na = int(sa.sum())
    if na == 0:
        return 0.0
    ha, wa = sa.shape
    hb, wb = sb.shape
    k = np.ones((7, 7), np.uint8)
    bd = cv2.dilate(sb.astype(np.uint8), k)

    def hits(dy: int, ddx: int, A, B) -> int:
        h_a, w_a = A.shape
        h_b, w_b = B.shape
        y0, y1 = max(0, dy), min(h_a, dy + h_b)
        x0, x1 = max(0, ddx), min(w_a, ddx + w_b)
        if y1 <= y0 or x1 <= x0:
            return 0
        return int((A[y0:y1, x0:x1] & B[y0 - dy:y1 - dy, x0 - ddx:x1 - ddx]).sum())

    # 粗搜纵向位移：1/2 分辨率、b 不膨胀（膨胀后密集页对谁都「差不多对得上」，峰不尖）
    q = 2
    As = cv2.resize(sa.astype(np.uint8), (wa // q, ha // q), interpolation=cv2.INTER_AREA) > 0
    Bs = cv2.resize(sb.astype(np.uint8), (wb // q, hb // q), interpolation=cv2.INTER_AREA) > 0
    best = q * max(range(-(Bs.shape[0] - 1), As.shape[0]),
                   key=lambda dy: hits(dy, dx // q, As, Bs))
    # 板上下移动后透视略有变化（横向比例差一点），整张图一个位移对不齐：
    # 分竖条，各自在全局位移附近 ±8px 微调
    B = bd > 0
    got = 0
    for c in range(LOST_STRIPS):
        c0, c1 = c * wa // LOST_STRIPS, (c + 1) * wa // LOST_STRIPS
        strip = np.zeros_like(sa)
        strip[:, c0:c1] = sa[:, c0:c1]
        if not strip.any():
            continue
        got += max(hits(best + dy, dx + ddx, strip, B)
                   for dy in range(-8, 9, 2) for ddx in range(-8, 9, 2))
    return 1.0 - got / na


def dedup(pages: list[dict], imgs: list[np.ndarray], valids: list[np.ndarray]) -> list[int]:
    """空板丢掉；同一 ROI 里页 A ⊆ 页 B（B 更全）→ 丢 A。返回保留页的下标。

    推拉前后的同一页、板被遮住时的局部视图、擦到一半的残留，都是别的页的子集。
    宁可多留不可漏：A 只在「A 的字都在 B 里」且「B 比 A 多出来的不少于 A 比 B 多出来的」
    时才丢（两份几乎一样时，留看清像素更多的那份）。笔画数不能直接比——人身上的亮边、
    被挡住没补上的地方都会让它失真。
    """
    S = [strokes(im, v) for im, v in zip(imgs, valids)]
    n = [int(m.sum()) for m in S]
    seen = [float(v.mean()) for v in valids]
    N = len(pages)
    keep = [n[i] >= MIN_STROKE_FRAC * S[i].size for i in range(N)]
    for i in range(N):
        if not keep[i]:
            pages[i]["dup_of"] = -1                                     # 空板
    cache: dict[tuple[int, int], float] = {}

    def lost(i: int, j: int) -> float:
        if (i, j) not in cache:
            dx = int(round((pages[j]["rect"][0] - pages[i]["rect"][0]) * imgs[i].shape[1]
                           / max(1, pages[i]["rect"][2] - pages[i]["rect"][0])))
            cache[(i, j)] = lost_frac(S[i], S[j], dx)
        return cache[(i, j)]

    def better(j: int, i: int) -> bool:
        """B=j 能代替 A=i 吗。

        板书越写越多：同一块板上更晚的那份通常更全，而它新写的字常被还站在板前的
        老师挡着（只按看清的区域比，看不出来）。所以更早的 B 要吞掉更晚的 A，必须
        明显更全；拿不准就两份都留。
        """
        lij = lost(i, j)
        # 大半被人挡着、填了底色的页：露出来的那点字只要基本都在别的页里就不留
        # （data/7：老师整段站在板前写，这一页几乎全是底色；完整版在板推走后另有一张）
        if lij > (MAX_LOST if seen[i] >= LOW_SEEN else LOW_SEEN_MAX_LOST):
            return False
        lji = lost(j, i)
        if lji <= MAX_LOST:                                 # 互相包含 = 同一页（推拉前后）：
            return (seen[j], n[j], j) > (seen[i], n[i], i)  # 留看得最清的那份
        if pages[j]["t1"] >= pages[i]["t1"]:
            return lji > lij
        return lji >= lij + EARLIER_MARGIN

    changed = True
    while changed:
        changed = False
        for i in sorted(range(N), key=lambda k: n[k]):
            if not keep[i]:
                continue
            for j in range(N):
                if i == j or not keep[j] or pages[i]["roi"] != pages[j]["roi"]:
                    continue
                if n[j] < 0.7 * n[i]:
                    continue
                if better(j, i):
                    keep[i] = False
                    pages[i]["dup_of"] = j
                    pages[i]["dup_lost"] = round(lost(i, j), 3)
                    changed = True
                    break
    return [i for i, k in enumerate(keep) if k]


# ───────────────────────────────────────────────────────────── 4. 精修
STATIC_NB = 8        # 一格（16 像素）里非板面像素 ≥ 它、且多数时刻如此 = 固定结构
OCC_PAD = 0.012     # 遮挡外扩（占画面宽度）：手、手里拿的书、衣服边
INSET = -6          # 原图像素；负 = 向外留边（带上板框，与真值裁法一致）
MAX_VIEWS = 16      # 一页最多取几帧原图来补被挡住的地方


def pick_views(page: dict, sc: dict) -> list[int]:
    """从截止时刻往回贪心选帧：每格取最晚一次没被挡住的画面。返回采样下标（新→旧）。"""
    x0, y0, x1, y1 = page["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    k3 = np.ones((3, 3), np.uint8)
    need = np.ones((gy1 - gy0, gx1 - gx0), bool)
    views = []
    i = page["i1"]
    while i >= page["i0"] and need.any() and len(views) < MAX_VIEWS:
        occ = cv2.dilate((sc["occ"][i, gy0:gy1, gx0:gx1] >= OCC_ON).astype(np.uint8), k3) > 0
        gain = need & ~occ
        if not views or gain.sum() >= max(4, 0.005 * need.size):
            views.append(i)
            need &= occ
            i -= 2
        else:
            i -= 1
    return views


def static_mask(page: dict, sc: dict, shape: tuple[int, int], crop: tuple[int, int, int, int],
                scale: float) -> np.ndarray:
    """这一页时间段里绝大多数时刻都不是板面色的地方 = 板框、横梁、话筒等固定结构（原图坐标、裁剪后）。

    它们不是遮挡：当成遮挡再外扩一圈，会把紧贴板沿的第一行字一起抹掉（data/2 实测）。
    """
    H, W = shape
    nb = sc["nb"][page["i0"]:page["i1"] + 1]
    st = (np.median(nb, axis=0) >= STATIC_NB).astype(np.uint8)        # 粗扫网格
    full = cv2.resize(st, (int(round(st.shape[1] * GRID / scale)), int(round(st.shape[0] * GRID / scale))),
                      interpolation=cv2.INTER_NEAREST)
    out = np.zeros((H, W), np.uint8)
    out[:min(H, full.shape[0]), :min(W, full.shape[1])] = full[:H, :W]
    x0, y0, x1, y1 = crop
    return cv2.dilate(out, np.ones((2 * GRID + 1, 2 * GRID + 1), np.uint8))[y0:y1, x0:x1] > 0


def render_page(page: dict, views: list[int], frames: dict[int, np.ndarray], cal: dict,
                person: dict[int, np.ndarray] | None = None,
                sc: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """原分辨率合成：新帧优先，被挡的像素用更早的帧补。

    每一帧都被挡住的像素填板面底色（那里的字本来就看不见；留人影只会干扰 OCR）。
    返回 (图, 看清过的像素掩码)。
    """
    feat = Feat(cal)
    s = 1.0 / feat.s
    H, W = frames[views[0]].shape[:2]
    x0, y0, x1, y1 = [int(round(v * s)) for v in page["rect"]]
    y0, y1 = max(0, y0 + INSET), min(H, y1 - INSET)
    x0, x1 = max(0, x0 + INSET), min(W, x1 - INSET)
    pad = max(15, int(round(OCC_PAD * W)))
    kpad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    static = (static_mask(page, sc, (H, W), (x0, y0, x1, y1), feat.s)
              if sc is not None else np.zeros((y1 - y0, x1 - x0), bool))
    out = None
    filled = None
    for i in views:
        f = frames[i]
        crop = f[y0:y1, x0:x1]
        _small, _board, _ink, blob, _g = feat.masks(f)
        occ = cv2.resize(blob.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        occ[y0:y1, x0:x1][static] = 0
        per = (person[i].astype(np.uint8) if person is not None and i in person
               else np.zeros((H, W), np.uint8))
        # 在整帧上外扩再裁：人在裁框外、手伸进来的情况也包进去
        per = cv2.dilate(per, kpad)[y0:y1, x0:x1] > 0
        occ = (cv2.dilate(occ, kpad)[y0:y1, x0:x1] > 0) | per
        if out is None:
            out, filled, unseen = crop.copy(), ~occ, per.copy()
        else:
            take = ~filled & ~occ
            out[take] = crop[take]
            filled |= take
            unseen &= per
    # 所有帧里都被**人**挡着的像素填板面底色（字本来就看不见，留人影只会干扰 OCR）。
    # 只按人形掩码填：颜色判出来的「遮挡」可能是板框阴影/粗粉笔，填了会抹掉字
    unseen &= ~filled
    if unseen.any():
        ref = filled & ~unseen
        bg = (np.median(out[ref].reshape(-1, 3), axis=0) if ref.any()
              else cv2.cvtColor(np.uint8([[feat.med]]), cv2.COLOR_LAB2BGR)[0, 0])
        out[unseen] = np.asarray(bg, np.uint8)
    return out, filled


def read_frames(video: str, cal: dict, t: np.ndarray, idx: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(video)
    out = {}
    for i in sorted(set(idx)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(t[i]) * cal["fps"])))
        ok, f = cap.read()
        if ok:
            out[i] = f
    cap.release()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sample-s", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--reuse-scan", action="store_true", help="复用 outdir/scan.npz（调分页用）")
    args = ap.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from boardloc import load_detector
    det = load_detector(args.device)
    if args.reuse_scan and (out / "scan.npz").exists():
        cal, sc = load_scan(out / "scan.npz")
        deliver(args.video, cal, sc, out, det)
        return 0
    cal = calibrate(args.video, det)
    t1 = time.time()
    print(f"[校准] {t1 - t0:.1f}s  ROI {cal['rois']}  Lab {np.round(cal['med'])}", flush=True)
    sc = scan(args.video, cal, args.sample_s, args.workers, det)
    t2 = time.time()
    print(f"[粗扫] {t2 - t1:.1f}s  {len(sc['t'])} 帧", flush=True)
    save_scan(out / "scan.npz", cal, sc)
    print(f"[缓存] {time.time() - t2:.1f}s → {out / 'scan.npz'}", flush=True)
    deliver(args.video, cal, sc, out, det)
    return 0


def deliver(video: str, cal: dict, sc: dict, out: Path, det=None) -> list[dict]:
    t0 = time.time()
    pages = paginate(cal, sc)
    views = [pick_views(p, sc) for p in pages]
    frames = read_frames(video, cal, sc["t"], [i for v in views for i in v])
    person = {}
    if det is not None:
        for i, f in frames.items():
            m = np.zeros(f.shape[:2], bool)
            for b in det.detect(f):
                if b.label == "person":
                    m |= b.mask
            person[i] = m
    views = [[i for i in v if i in frames] for v in views]
    ok = [k for k, v in enumerate(views) if v]
    pages, views = [pages[k] for k in ok], [views[k] for k in ok]
    rend = [render_page(p, v, frames, cal, person, sc) for p, v in zip(pages, views)]
    imgs, valids = [r[0] for r in rend], [r[1] for r in rend]
    kept = dedup(pages, imgs, valids)
    if os.environ.get("BOARDSCAN_DEBUG"):           # 去重前的全部页，调去重用
        (out / "raw").mkdir(exist_ok=True)
        for k, (p, im) in enumerate(zip(pages, imgs)):
            cv2.imwrite(str(out / "raw" / f"p{k:03d}.png"), im)
        (out / "raw" / "pages.json").write_text(json.dumps(
            [{"k": k, "roi": p["roi"], "band": p["band"], "t0": p["t0"], "t1": p["t1"],
              "cause": p["cause"], "cells": p["cells"], "dup_of": p.get("dup_of"),
              "lost": p.get("dup_lost"), "kept": k in kept, "image": f"p{k:03d}.png"}
             for k, p in enumerate(pages)], indent=1), encoding="utf-8")
    print(f"[分页] {len(pages)} 页 → 去重后 {len(kept)} 页", flush=True)
    (out / "boards").mkdir(exist_ok=True)
    for old in (out / "boards").glob("*.png"):
        old.unlink()
    rows, count = [], {}
    for k in kept:
        p, v = pages[k], views[k]
        key = (p["roi"], p["band"])
        n = count.get(key, 0)
        count[key] = n + 1
        stem = f"b{p['roi']:02d}e{p['band']:02d}_s{n:02d}"
        cv2.imwrite(str(out / "boards" / f"{stem}.png"), imgs[k])
        rows.append({"stem": stem, "image": f"boards/{stem}.png", "board_id": p["roi"],
                     "t_start": p["t0"], "t_done": p["t1"], "t_picked": float(sc["t"][v[0]]),
                     "cause": p["cause"], "cells": p["cells"], "views": len(v),
                     "rect": p["rect"], "keep": True})
    (out / "boards.json").write_text(json.dumps(
        {"video": video, "boards": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[分页+精修] {time.time() - t0:.1f}s  {len(rows)} 页", flush=True)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
