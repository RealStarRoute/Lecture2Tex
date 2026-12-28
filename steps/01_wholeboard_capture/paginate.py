"""阶段 ①-3：布局分段、黑板/分栏 PPT/画中画 PiP 分页。"""
from __future__ import annotations

import cv2
import numpy as np

from scan_config import (
    BAND_NB_MAX, CONFIRM, EDGE_THR, ERASE_MIN_CELLS, ERASE_PART, ERASE_QUIET,
    ERASE_WINDOW, GRID, INK_ON, INK_STRONG, MERGE_GAP_S, MIN_BAND, MIN_EPOCH_S,
    MIN_PAGE_CELLS, OCC_ON, PERSIST_S, SEP, SETTLE, SLIDE_BRIGHT,
    SLIDE_BRIGHT_FRAC, SLIDE_CUT, SLIDE_MERGE_CHANGE, SLIDE_MIN_PAGE_S,
    SLIDE_QUIET, SLIDE_SETTLE_S, STATIC_NB, WS,
)
from scanner import Feat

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




def slots_of(cal: dict, sc: dict) -> list[dict]:
    """每个 ROI 的每个布局段里的每块板 → 一个「板位」：网格坐标矩形 + 采样下标范围。"""
    feat = Feat(cal)
    out = []
    for r, (x0, y0, x1, y1) in enumerate(feat.rois):
        for e in layout_epochs(sc["edge"][r], sc["rowp"][r], sc["t"]):
            # 左右边框：段内非板面比例高的列裁掉；若教室有左右并排两块独立黑板，全部保留
            cm = np.median(sc["colp"][r][e["i0"]:e["i1"]], axis=0)
            runs = [(a, b) for a, b in _runs(cm < 0.6) if b - a >= 0.3 * len(cm)]
            col_runs = runs if runs else [(0, len(cm))]
            band_id = 0
            for ca, cb in col_runs:
                for a, b in e["bands"]:
                    out.append({"roi": r, "band": band_id, "i0": e["i0"], "i1": e["i1"],
                                "rect": [x0 + ca, y0 + a, x0 + cb, y0 + b]})     # 960 坐标
                    band_id += 1
    return out


def slot_brightness(slot: dict, sc: dict) -> np.ndarray:
    """该板位每个采样时刻的平均灰度（只取它自己的矩形，不拿整块 ROI 平均）。

    一个 ROI 里可能同时有投影幕和粉笔板，整块 ROI 平均会把局部 PPT 拉暗。
    ``gray`` 是粗扫保存的分区平均灰度网格；老缓存没有它时才退回 ROI 平均。
    """
    if sc.get("gray") is not None:
        x0, y0, x1, y1 = slot["rect"]
        gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
        return sc["gray"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1].mean(axis=(1, 2))
    return sc["gmean"][slot["i0"]:slot["i1"], slot["roi"]]


def is_slide_slot(slot: dict, sc: dict) -> bool:
    """这段板位是「投影幕/白板」而不是粉笔黑板吗？

    判据只有一条：该板位自己的平均灰度。投影屏/白板整片是亮的（data/3 实测 200+），
    粉笔黑板是暗底（data/2 实测 40~90）。用「亮底采样占比」而不是平均值，
    这样板写到一半、老师挡住半块时也不会误判。
    """
    g = slot_brightness(slot, sc)
    if len(g) == 0:
        return False
    return float((g >= SLIDE_BRIGHT).mean()) >= SLIDE_BRIGHT_FRAC


def slide_pages(slot: dict, sc: dict) -> list[dict]:
    """按整页画面的突变切分 PPT，取每页切换前的最后完整画面。

    不能按静止段逐段出图：动画展开会产生多个稳定段，每张都像一页。
    这里比较相邻采样的灰度直方图（只统计看得见的格子），直方图明显不同才翻页；
    增加一个要点、展开一行公式这类动画不会改变整页灰度分布，因此不会出半成品。
    """
    if sc.get("gray") is None:
        return slide_pages_stable(slot, sc)
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    gray = sc["gray"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1]
    dark = sc["dark"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= INK_STRONG
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    n = len(t)
    if n == 0:
        return []
    hist = []
    for i in range(n):
        values = gray[i][~occ[i]]
        h = np.histogram(values, bins=16, range=(0, 256))[0].astype(np.float64)
        hist.append(h / max(1.0, h.sum()))
    dist = np.zeros(n, np.float64)
    for i in range(1, n):
        d_hist = 1.0 - np.minimum(hist[i], hist[i - 1]).sum()
        # 纯文字白底 PPT 页间灰度直方图几乎不动（data/3/2 的 18~56 分钟整段
        # dist<0.15，25 次翻页全漏）。补两路「内容网格」信号：翻页的本质是
        # 旧内容消失（missing，data/3/2 翻页实测 0.5+，动画/书写 ≈0）或整页
        # 大幅重组（Jaccard≥0.55，覆盖「新页包含旧页」的展开式翻页；阈值卡
        # 在 data/3/1 动画步进分布之上——0.2~0.5 的小步进不能当翻页，否则
        # data/3/1 实测 46 板会碎成 79 页）。dark 在粗扫时已剔除遮挡。
        missing = float((dark[i - 1] & ~dark[i]).sum()) / max(1, int(dark[i - 1].sum()))
        u = dark[i] | dark[i - 1]
        d_grid = float((dark[i] ^ dark[i - 1]).sum()) / max(1, int(u.sum()))
        dist[i] = max(d_hist, missing, d_grid if d_grid >= 0.55 else 0.0)

    # 大幅变化后下一帧恢复稳定才算翻页，避免镜头抖动/单帧噪声触发。
    bounds = [0]
    for i in range(1, n - 1):
        if dist[i] >= SLIDE_CUT and dist[i + 1] <= SLIDE_CUT * 0.5:
            # A new slide can show just its title for one frame, then reveal
            # its body. Taking i-1 as the old page loses all its contents.
            # Shift only if the intervening ink belongs to the new page and
            # the settled views are distinct (not a blink of the same slide).
            cut = i
            if (i >= bounds[-1] + 3 and dist[i-1] >= SLIDE_CUT
                    and dist[i-2] <= SLIDE_CUT * .5
                    and t[i] - t[i-1] <= 2 and t[i-2] - t[bounds[-1]] >= SLIDE_MIN_PAGE_S):
                old, title, new = dark[i-2:i+1]
                size, prior = int(title.sum()), int(old.sum())
                if (size >= MIN_PAGE_CELLS and prior >= MIN_PAGE_CELLS
                        and size <= .5 * new.sum()
                        and (title & ~new).sum() <= .05 * size
                        and (old & ~new).sum() >= .5 * prior
                        and (old & ~title).sum() >= .5 * prior):
                    cut -= 1
            bounds.append(cut)
    bounds.append(n)

    pages: list[dict] = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 2 or t[b - 1] - t[a] < SLIDE_MIN_PAGE_S:
            continue
        pick = b - 1
        content = int(dark[pick].sum())
        if content < MIN_PAGE_CELLS:
            # 翻页瞬间旧页已撤、新页未显（data/3/4 实测 pick 帧 dark=0，整页
            # 6 分钟讲解因此丢失）。本页时段里总有内容放完的稳定帧：取 dark
            # 最多的帧；整段都没内容才算空页。范围必须限在本页对 [a, b) 内，
            # 否则会选到别的页的帧、产生 i1 < i0 的乱序页。
            seg = dark[a:b]
            alt = a + int(np.argmax(seg.sum(axis=(1, 2))) if seg.ndim == 3
                          else np.argmax(seg.sum(axis=1)))
            if int(dark[alt].sum()) < MIN_PAGE_CELLS:
                continue
            pick = alt
            content = int(dark[pick].sum())
        sig = dark[pick]
        page = {"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                "i0": slot["i0"] + a, "i1": slot["i0"] + pick,
                "t0": float(t[a]), "t1": float(t[pick]),
                "cells": content, "cause": "slide", "grid": sig.copy()}
        # 直方图很接近的重复段只留最后一张（回到上一页再展开时不重复截）。
        if pages:
            prev = pages[-1]
            pa, pb = prev["grid"], sig
            changed = float((pa ^ pb).sum()) / max(1, int(pa.sum()), int(pb.sum()))
            missing = float((pa & ~pb).sum()) / max(1, int(pa.sum()))
            if missing <= 0.03 or changed <= SLIDE_MERGE_CHANGE:
                # 图像取最后状态，但**时间起点保留前一段的**：新页包含旧页全部
                # 内容时（data/3/2 的 4783-5111s 推导页 → 5112s 展开页），整段
                # 替换会把旧页几分钟的讲解窗口整个丢掉——⑤ 互证按板窗口对齐
                # 语音，窗口没了这段板书就全没了。
                page["i0"] = prev["i0"]
                page["t0"] = prev["t0"]
                pages[-1] = page
                continue
        pages.append(page)
    return pages


def slide_pages_stable(slot: dict, sc: dict) -> list[dict]:
    """投影课分页：只在「整页稳定显示够久」之后取一帧。

    为什么不按擦除：PPT 翻页是整屏替换、动画是一步步加元素，都没有「擦掉一片字」
    这个动作；按擦除分页会把动画中间态和翻页残影都截进来。这里只看静止：
    连续 SLIDE_SETTLE_S 秒画面几乎不变（变化 ≤ SLIDE_QUIET 格子的比例），
    就在这段静止的末尾取一帧——那时这一页已经放完、动画也走完了。
    """
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    dark = sc["dark"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= INK_STRONG
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    n = len(t)
    if n == 0:
        return []
    cells = dark.shape[1] * dark.shape[2]
    # 相邻两帧的变化率：只比两边都看得见的格子（人挡住的不算「变了」）
    change = np.zeros(n, np.float32)
    for i in range(1, n):
        vis = ~(occ[i] | occ[i - 1])
        if not vis.any():
            change[i] = 1.0
            continue
        change[i] = float((dark[i] != dark[i - 1])[vis].mean())
    quiet = change <= SLIDE_QUIET
    quiet[0] = True if n > 1 else False
    settle_n = max(2, int(round(SLIDE_SETTLE_S / max(1e-6, float(np.median(np.diff(t))) if n > 1 else 1.0))))

    def merge_into(pages: list[dict], start: int, pick: int, content: int) -> None:
        """把动画中间态并到该页最后一次完整显示，而不是每次稳定都新建一页。"""
        sig = dark[pick]
        page = {"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                "i0": slot["i0"] + start, "i1": slot["i0"] + pick,
                "t0": float(t[start]), "t1": float(t[pick]),
                "cells": content, "cause": "slide", "grid": sig.copy()}
        if not pages:
            pages.append(page)
            return
        prev = pages[-1]
        # 只与同一块幕布的上一页合并。连续动画通常只增加内容；若新画面丢掉
        # 了上一页较多内容，就是换页了，不能合并（“定理→证明”属于同页展开）。
        a, b = prev["grid"], sig
        prev_n = int(a.sum())
        missing = float((a & ~b).sum()) / max(1, prev_n)
        changed = float((a ^ b).sum()) / max(1, int(a.sum()), int(b.sum()))
        if prev_n and (missing <= 0.03 or changed <= SLIDE_MERGE_CHANGE):
            # 内容只小幅增删：同页的动画/展开，保留最后一次完整状态；
            # 内容大幅更换才是另一页。不能只看“新增像素”，否则同页改字也会多截。
            pages[-1] = page
            return
        pages.append(page)

    pages: list[dict] = []
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and quiet[j + 1]:
            j += 1
        if (j - i + 1) >= settle_n and t[j] - t[i] >= SLIDE_MIN_PAGE_S:
            # 取稳定段的最后一帧，确保是这一页全部展开后的状态；不能为了避开
            # 淡入而往前退几秒，否则可能截到还没出全的半页。
            pick = j
            content = int(dark[pick].sum())
            if content >= MIN_PAGE_CELLS:
                merge_into(pages, i, pick, content)
        i = j + 1
    return pages


def board_pages(slot: dict, sc: dict) -> list[dict]:
    """一个板位（布局不变的一段时间里的一块板）→ 若干快照。

    板书课「宁多勿漏」：只要有明显一批字被擦掉（整板擦或擦一半都算），就在擦之前、
    板上字最多的那一刻出一张快照；快照之间谁是谁的子集交给 dedup 判断。

    投影课（亮底）不按擦除：PPT 翻页是整屏替换、动画是一步步加内容，都没有「擦掉
    一片字」的动作。改成「整页静止够久才取一帧」，见 slide_pages()。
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

    # 混合课的小段仍要求连续 CONFIRM 帧确认墨迹，纯板书课阈值不变。
    minimum = 10 if slot.get("mixed") else MIN_PAGE_CELLS

    def snap(j: int, i_from: int, cause: str) -> None:
        if cur[j] >= minimum:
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
            # 这次擦除从哪开始：往回找窗口累计还在噪声水平的最后时刻。
            # rem[s0] 刚越过 quiet，说明第一批真正被擦的字就在 s0 附近（最多往前退 CONFIRM 步），
            # 不再盲目减整个 ERASE_WINDOW（原写法会丢掉擦前最后 19 秒，且导致与上次擦除的
            # last 重叠而产生 i0==i1 的单帧死页）。
            s0 = i
            while s0 > last and s0 > i - 2 * w and rem[s0 - 1] > quiet:
                s0 -= 1
            pre = s0
            while pre > last and pre > s0 - CONFIRM and removed[pre - 1] > 0:
                pre -= 1
            lo, hi = last, max(last + 1, pre)
            j = lo + int(np.argmax(cur[lo:hi]))                 # 擦之前字最多的那一刻
            snap(j, last, "erase")
            # 等这次擦除结束（窗口累计回到噪声水平）再继续检测下一次，
            # 但下一页的起始帧 last 锚定在实际最后一次擦除发生处（而非 20 秒后的卷积尾巴），
            # 避免把擦完后 20 秒的干净帧全部吞掉导致下一页只剩 1 帧。
            k = i
            last_rm = i
            rm_floor = max(2, int(quiet // max(1, w)))
            while k < n and rem[k] > quiet:
                if removed[k] > rm_floor:
                    last_rm = k
                k += 1
            last = min(max(j + 1, last_rm + 1), n - 1)
            i = k
        else:
            i += 1
    if last < n - 1:
        j = last + int(np.argmax(cur[last:]))
        snap(j, last, "end")
        if (j < n - 1 and cur[-1] >= minimum
                and not np.array_equal(states[j], states[n - 1])):
            snap(n - 1, last, "end")                             # 结尾的状态和字最多时不同，也留一张
    return pages


def paginate_slot(slot: dict, sc: dict) -> list[dict]:
    """按帧区分 PPT 与板书，在同一板位内也避免把 PPT 翻页当擦板。

    整个板位以亮底为主 → 全走幻灯片稳定分页；混合板位 → 连续亮底区间走幻灯片
    分页，其余区间走原来的板书擦除分页。板书课没有亮底帧，行为完全不变。
    """
    if is_slide_slot(slot, sc):
        return slide_pages(slot, sc)
    bright = slot_brightness(slot, sc) >= SLIDE_BRIGHT
    t = sc["t"][slot["i0"]:slot["i1"]]
    if len(t) == 0:
        return []
    settle_n = max(2, int(round(SLIDE_SETTLE_S / max(1e-6, float(np.median(np.diff(t))) if len(t) > 1 else 1.0))))
    slide_runs = [(a, b) for a, b in _runs(bright)
                  if b - a >= settle_n and t[b - 1] - t[a] >= SLIDE_SETTLE_S]
    if not slide_runs:
        return board_pages(slot, sc)
    pages = []
    prev = 0
    for a, b in slide_runs:
        if a > prev:
            sub = dict(slot, i0=slot["i0"] + prev, i1=slot["i0"] + a)
            pages += board_pages(sub, sc)
        sub = dict(slot, i0=slot["i0"] + a, i1=slot["i0"] + b)
        pages += slide_pages(sub, sc)
        prev = b
    if prev < len(t):
        sub = dict(slot, i0=slot["i0"] + prev, i1=slot["i1"])
        pages += board_pages(sub, sc)
    return pages


def layout_modes(cal: dict, sc: dict) -> np.ndarray | None:
    """每一采样帧属于哪种布局：True=投影幕/PPT 模式，False=全教室录像。

    判据是**结构**，不是亮度：PPT 录屏在画面约 75% 处有一道竖直断崖
    （左边幻灯片 / 右边深色栏目）；全教室录像没有这道边，右侧也不是深色。
    这样深色模板的 PPT 也不会被误判成教室（data/3 的 s18/s20 实测）。
    """
    gray = sc.get("gray")
    if gray is None:
        return None
    n, H, W = gray.shape
    col = gray.mean(axis=1).astype(np.float32)          # (n, W) 每列平均亮度
    cs = np.cumsum(col, axis=1)
    best_drop = np.full(n, -1e9, np.float32)
    best_right = np.zeros(n, np.float32)
    bx0, bx1 = int(W * 0.60), int(W * 0.85)
    for bx in range(bx0, bx1):
        left = (cs[:, bx - 1] - cs[:, max(0, bx - 5)]) / max(1, bx - max(0, bx - 5))
        right = (cs[:, W - 1] - cs[:, bx - 1]) / max(1, W - bx)
        drop = left - right
        upd = drop > best_drop
        best_drop[upd] = drop[upd]
        best_right[upd] = right[upd]
    A = (best_drop > 80) & (best_right < 120)
    # 去掉 1~2 帧的抖动，再补上短暂相反判定
    if len(A) > 5:
        for _ in range(2):
            pad = np.r_[A[0], A, A[-1]]
            A = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
    return A


def slide_bbox(page: dict, sc: dict, cal: dict) -> list[int] | None:
    """PPT 页的完整投影幕矩形（960 宽坐标系）。

    取该帧最大的亮底连通块。这样右侧深色栏目、桌面任务栏都不会进裁剪。
    """
    gray = sc.get("gray")
    if gray is None or page["i1"] >= len(gray):
        return None
    img = gray[page["i1"]]
    mask = (img > 150).astype(np.uint8)
    if mask.mean() < 0.05:
        return None
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 0.08 * mask.size:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    pad = 2
    # 右侧栏目 / 小视频窗的起点 = 从右往左一大片持续深色的列。
    # PPT 的真实宽度由这条竖直分界线决定，不能按固定比例裁（data/3 实测
    # PPT 到画面的 75%，按 65% 裁会切掉右边一截）。
    col = img.mean(axis=0)
    boundary = None
    for bx in range(int(gray.shape[2] * 0.45), gray.shape[2]):
        if float(col[bx:].mean()) < 120 and float(col[bx:].std()) < 45:
            boundary = bx
            break
    x_end = ((boundary + pad) if boundary is not None else (x + w + pad)) * GRID
    box = [int(max(0, (x - pad) * GRID)), int(max(0, (y - pad) * GRID)),
           int(min(gray.shape[2] * GRID, x_end)),
           int(min(gray.shape[1] * GRID, (y + h + pad) * GRID))]
    # 深色列搜索可能落到亮块左侧（右侧窄栏帧上实测），框会变成 x1 <= x0——
    # 这样的框渲染出来是空图，直接报失败让调用方丢页。
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def classroom_board_bbox(page: dict, sc: dict, cal: dict,
                         A: np.ndarray | None) -> list[int] | None:
    """全教室录像里的黑板矩形：按深色列剖面找板，排除左侧亮幕布和右边缘。

    投影幕即使偏暗，也往往贴着画面左边、纹理与黑板不同；黑板是一块**居中的
    深色竖条**（data/3 实测板约占画面 35%–65%）。这里按列统计深色占比，
    取不贴边、面积最大的一条；上下再用同样的剖面收紧。幕布挡住时，从同一段
    录像前后 60 秒取更大范围的板边补回。
    """
    gray = sc.get("gray")
    if gray is None:
        return None
    H, W = gray.shape[1], gray.shape[2]
    rx0, ry0, rx1, ry1 = cal["rois"][page["roi"]]
    sx, sy = 960.0 / cal["size"][0], 540.0 / cal["size"][1]
    hx0, hy0 = max(0, int(rx0 * sx) // GRID), max(0, int(ry0 * sy) // GRID)
    hx1, hy1 = min(W, -(-int(rx1 * sx) // GRID)), min(H, -(-int(ry1 * sy) // GRID))
    if hx1 - hx0 < 8 or hy1 - hy0 < 8:
        return None

    def runs(mask: np.ndarray, min_len: int):
        d = np.diff(np.r_[0, mask.astype(np.int8), 0])
        return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
                if b - a >= min_len]

    def profile_box(i: int):
        img = gray[i]
        dark = (img < 110) & (img > 8)
        # 列：深色占比高的一条竖带。贴画面左右边的幕布/墙不算黑板。
        col = dark[hy0:hy1, hx0:hx1].mean(axis=0)
        cands = [(a + hx0, b + hx0) for a, b in
                 runs(col > 0.55, max(8, int(0.06 * W)))]
        edge = int(0.02 * W)
        inner = [(a, b) for a, b in cands if a > hx0 + edge and b < hx1 - edge]
        pool = inner or cands
        if not pool:
            return None
        a, b = max(pool, key=lambda ab: (ab[1] - ab[0]) *
                   float(col[ab[0] - hx0:ab[1] - hx0].mean()))
        # 行：在选中的竖带里找最长的深色横带
        row = dark[hy0:hy1, a:b].mean(axis=1)
        rr = [(c + hy0, d + hy0) for c, d in
              runs(row > 0.45, max(6, int(0.06 * H)))]
        if not rr:
            return None
        c, d = max(rr, key=lambda cd: cd[1] - cd[0])
        return (a, c, b, d)

    box = profile_box(page["i1"])
    if box is None:
        return None
    bx0, by0, bx1, by1 = box
    # 幕布部分遮挡时，从同段全教室帧里找更完整的板边（同一条竖带才并）
    if A is not None:
        for i in list(range(page["i1"], min(len(gray), page["i1"] + 60), 5)) + \
                 list(range(page["i1"], max(0, page["i1"] - 60), -5)):
            if 0 <= i < len(A) and A[i]:
                continue
            other = profile_box(i)
            if other is None:
                continue
            ox0, oy0, ox1, oy1 = other
            if abs(ox0 - bx0) <= 0.12 * W and abs(ox1 - bx1) <= 0.12 * W:
                bx0, bx1 = min(bx0, ox0), max(bx1, ox1)
                by0, by1 = min(by0, oy0), max(by1, oy1)
    if (bx1 - bx0) < 0.10 * W or (by1 - by0) < 0.08 * H:
        return None
    return [int(bx0 * GRID), int(by0 * GRID), int(bx1 * GRID), int(by1 * GRID)]


def split_classroom_page(p: dict) -> list[dict]:
    """教室黑板是上下两块时，拆成上/下两个板页。

    data/3 的黑板横梁在板面中线附近；两块板各自独立成页，避免上半页的
    板书和下半页的内容被 OCR/提图混在一起。只对“PPT 录屏课里的教室段”
    启用（调用方保证），普通板书课不拆。
    """
    x0, y0, x1, y1 = p["rect"]
    mid = (y0 + y1) // 2
    if mid - y0 < 40 or y1 - mid < 40:
        return [p]
    top = dict(p); bot = dict(p)
    top["rect"] = [x0, y0, x1, mid - 2]
    bot["rect"] = [x0, mid + 2, x1, y1]
    top["roi"] = int(p["roi"]) * 2
    bot["roi"] = int(p["roi"]) * 2 + 1
    top["band"] = int(p.get("band") or 0) * 2
    bot["band"] = int(p.get("band") or 0) * 2 + 1
    return [top, bot]


def is_blank_split_panel(page: dict, sc: dict) -> bool:
    """Reject only panels with no local bright strokes in their interior.

    ``gray`` is already GRID-pooled, so even faint chalk can have only a few
    levels of contrast. A small white top-hat removes smooth illumination rather
    than comparing absolute brightness. Ignore five grid cells of frame/seam
    (20 scan pixels: the frame can extend well inside the estimated crop);
    two contrasting interior cells suffice to keep even very sparse writing.
    Missing, clipped, tiny or substantially occluded observations are uncertain:
    keep them for the later full-resolution filtering instead of losing content.
    """
    gray = sc.get("gray")
    i = page["i1"]
    if gray is None or not 0 <= i < len(gray):
        return False
    x0, y0, x1, y1 = page["rect"]
    h, w = gray.shape[1:]
    a, b, c, d = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    if not (0 <= a < c <= w and 0 <= b < d <= h):
        return False
    border = 5
    if min(d - b, c - a) < 2 * border + 5:
        return False
    interior = np.s_[b + border:d - border, a + border:c - border]
    occ = sc.get("occ")
    if occ is not None and (i >= len(occ) or
                            float((occ[i][interior] >= OCC_ON).mean()) > 0.1):
        return False
    sub = np.ascontiguousarray(gray[i][interior])
    contrast = cv2.morphologyEx(sub, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
    return int(np.count_nonzero(contrast >= 6)) < 2


def _dark_editor_slide(p: dict, sc: dict) -> bool:
    """编辑器中的深底图会像上下两块黑板；用两侧灰色画布和工具栏辨认。"""
    gray = sc.get("gray")
    if (p.get("cause") != "slide" or p["roi"] != 0 or gray is None
            or not 0 <= p["i0"] < p["i1"] < len(gray)):
        return False
    _, h, w = gray.shape
    if h < 48 or w < 96:
        return False
    for i in (p["i0"], p["i1"]):
        img = gray[i]
        # 取画布内侧，避开左侧缩略图、右上小窗、底部任务栏。
        body = img[h//3:9*h//10]
        left = body[:, w//5:w//4]
        right = body[:, 9*w//10:19*w//20]
        if not (175 < left.mean() < 235 and abs(left.mean()-right.mean()) < 4
                and max(left.std(), right.std()) < 3):
            return False
        title = img[:h//20, :2*w//3]
        ribbon = img[h//12:h//7, :2*w//3]
        center = body[:, 2*w//5:7*w//10]
        if not (title.mean() < 150 and ribbon.mean() > 180 and ribbon.std() > 4
                and (center < 100).mean() > .5):
            return False
    return True


def _full_slide_sections(page, box, sc):
    """Recheck long narrow tracking bands against both halves of the actual slide."""
    if page.get("cause")!="slide" or sc.get("gray") is None or sc.get("dark") is None:
        return []
    start,end = page["i0"],page["i1"]
    x,y,r,b = box
    left,top,right,bottom = page["rect"]
    if (end-start<32 or bottom-top>.72*(b-y) or x or y
            or r < .54*sc["gray"].shape[2]*GRID):
        return []
    cuts = slide_pages(dict(i0=start,i1=end+1,rect=box,roi=page["roi"],band=page["band"]),sc)
    stable = [q for q in cuts if q["t1"]-q["t0"]>=12]
    if len(stable)<2 or stable[0]["i0"]!=start or stable[-1]["i1"]!=end:
        return []
    for prev,cur in zip(stable,stable[1:]):
        if cur["t0"]-prev["t1"]>12:
            return []
        a,c = prev["grid"],cur["grid"]
        if min(a.sum(),c.sum())<.018*a.size or (a & c).sum()>.52*min(a.sum(),c.sum()):
            return []
        for q in (prev,cur):
            view = sc["gray"][q["i1"]-2:q["i1"]+1,:b//GRID,:r//GRID]
            if view.mean()<178 or np.mean(np.abs(view[0].astype(np.int16)-view[-1])>36)>.026:
                return []
    return [dict(page,**q,mode="ppt") for q in stable]


def apply_layout_modes(cal: dict, sc: dict, pages: list[dict]) -> list[dict]:
    """按布局模式过滤页面：PPT 页只留左侧投影幕，丢掉右侧栏目。"""
    A = layout_modes(cal, sc)
    if A is None or float(A.mean()) < 0.25:
        return pages                     # 板书课：完全走原来的逻辑
    ppt_video = True
    out = []
    for p in pages:
        i0, i1 = p["i0"], min(p["i1"], len(A) - 1)
        if i1 < i0:
            continue
        frac = float(A[i0:i1 + 1].mean())
        if frac < 0.5 and _dark_editor_slide(p, sc):
            # 编辑器可以跨过侧栏模式下的录屏分界线，保留整帧给后续画布提取。
            h, w = sc["gray"].shape[1:]
            p["rect"] = [0, 0, w * GRID, h * GRID]
            p["mode"] = "ppt"
        elif frac >= 0.5:                  # PPT 模式
            if p["roi"] != 0:
                continue                 # 右侧栏目整列裁掉
            box = slide_bbox(p, sc, cal)
            if box is not None:
                if cal.get("ppt_layout")=="sidebar" and frac>=.9:
                    segments = _full_slide_sections(p,box,sc)
                    if segments:
                        out.extend(segments)
                        continue
                p["rect"] = box
            p["mode"] = "ppt"
        else:
            p["mode"] = "classroom"
            box = classroom_board_bbox(p, sc, cal, A)
            if box is not None:
                p["rect"] = box
            # 空黑板（整段平均墨迹 < MIN_PAGE_CELLS）不是内容。PPT 课里这种段多半
            # 是老师切了全屏课件或过渡画面（drop≈0 被判教室）：黑板上没有字，但
            # 课件有——有亮底大块就按 slide 取课件页，否则整页丢弃，别让空板/假板
            # 流到 OCR 和写稿（data/3/2 实测 4 段假板条墨迹为 0；真板书段 100+ 格，
            # data/3/1 的教室黑板全部有字，不受影响）。
            dark_seg = sc.get("dark")
            if ppt_video and dark_seg is not None:
                x0, y0, x1, y1 = p["rect"]
                region = dark_seg[i0:max(i0 + 1, i1), y0 // GRID:-(-y1 // GRID),
                                  x0 // GRID:-(-x1 // GRID)]
                ink = float((region >= INK_STRONG).mean(axis=0).sum()) if region.size else 0.
                if ink < MIN_PAGE_CELLS and not (10 <= p.get("cells", 0) < MIN_PAGE_CELLS and box is not None):
                    box2 = slide_bbox(p, sc, cal)
                    if box2 is not None:
                        p["rect"] = box2
                        p["mode"] = "ppt"
                        out.append(p)
                    continue
            # 全教室录像里亮着的投影幕不是黑板：裁剪区里深色像素太少就丢掉。
            # PPT 课例外：这多半是老师切了全屏课件（drop≈0 被判教室、课件文字
            # 多到空板判据不触发，data/3/4 实测一页 10 分钟推导被丢）——
            # 有亮底大块就按 slide 取课件页，否则才丢。
            gray = sc.get("gray")
            if gray is not None and p["i1"] < len(gray):
                x0, y0, x1, y1 = p["rect"]
                sub = gray[p["i1"], y0 // GRID:-(-y1 // GRID), x0 // GRID:-(-x1 // GRID)]
                if sub.size and float((sub < 150).mean()) < 0.45:
                    box2 = slide_bbox(p, sc, cal) if ppt_video else None
                    if box2 is not None:
                        p["rect"] = box2
                        p["mode"] = "ppt"
                        out.append(p)
                    continue
            # 一条窄带（例如只有话筒/桌面）不是整板
            if (p["rect"][2] - p["rect"][0]) < 0.15 * 960 or \
                    (p["rect"][3] - p["rect"][1]) < 0.12 * 540:
                continue
            # PPT 录屏课里的教室黑板若是上下叠放两块（纵横比 >= 0.55），拆开各自成页；
            # 宽扁单排横板（如高等代数左右分块黑板，h/w ≈ 0.35）不纵向腰斩。
            # 空白面板（没写字的那半块）不进板表，否则 OCR/提图会拿它当一页。
            if ppt_video:
                rw = max(1, p["rect"][2] - p["rect"][0])
                rh = max(1, p["rect"][3] - p["rect"][1])
                if rh / rw >= 0.55:
                    for q in split_classroom_page(p):
                        if is_blank_split_panel(q, sc):
                            continue
                        out.append(q)
                    continue
            # 裁剪区左边仍是一片亮幕布（没能找到黑板左沿）→ 不要把这页当黑板
            if gray is not None and p["i1"] < len(gray):
                x0, y0, x1, y1 = p["rect"]
                strip = gray[p["i1"], y0 // GRID:-(-y1 // GRID),
                             x0 // GRID:max(x0 // GRID + 1, -(-x1 // GRID) // 6)]
                if strip.size and float(strip.mean()) > 150:
                    continue
        out.append(p)
    return out


def classify_pip_frames(cal: dict, sc: dict) -> np.ndarray:
    """对画中画 PiP PPT 课的每一粗扫帧判别：True = PPT 直接展示帧，False = 教室/其他帧。

    判别时屏蔽已标定的现场摄像头画中画区域（pip_box）与底部 5% 水印/任务栏，
    只看主画面亮底占比与均值（实测 PPT 帧 bright_frac ≥ 0.70 / mean ≈ 217，
    教室帧即便降下银幕 bright_frac ≤ 0.25 / mean ≤ 136，桌面壁纸 bright_frac < 0.05）。
    """
    gray = sc.get("gray")
    n = len(sc["t"])
    if gray is None or n == 0:
        return np.zeros(n, dtype=bool)
    _, gh, gw = gray.shape
    W, H = cal["size"]
    sx, sy = (gw / float(W)), (gh / float(H))
    main_mask = np.ones((gh, gw), dtype=bool)
    main_mask[int(gh * 0.95):, :] = False
    pip_box = cal.get("pip_box")
    if pip_box is not None:
        px0 = max(0, int(np.floor(pip_box[0] * sx)) - 1)
        py0 = max(0, int(np.floor(pip_box[1] * sy)) - 1)
        px1 = min(gw, int(np.ceil(pip_box[2] * sx)) + 1)
        py1 = min(gh, int(np.ceil(pip_box[3] * sy)) + 1)
        main_mask[py0:py1, px0:px1] = False
    if not main_mask.any():
        main_mask[:] = True

    vals = gray[:, main_mask]
    bright_frac = (vals > 175).mean(axis=1)
    main_mean = vals.mean(axis=1)
    is_ppt = (bright_frac >= 0.45) & (main_mean >= 165.0)
    if len(is_ppt) > 5:
        for _ in range(2):
            pad = np.r_[is_ppt[0], is_ppt, is_ppt[-1]]
            is_ppt = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
    return is_ppt


def _split_classroom_subpanels(r_idx: int, rx0: int, ry0: int, rx1: int, ry1: int,
                               sc: dict, is_ppt: np.ndarray) -> list[tuple[int, int, int, int]]:
    """若一个教室黑板 ROI 横跨左右两块并排黑板（中间有固定金属竖框/墙缝），按低分位非板面列剖面拆开。

    用非 PPT 帧 colp 的 25% 分位数（而非中位数）：临时降下的投影银幕在升起时段 colp≈0，
    不会被当成固定竖框；真正的两板中缝在几乎所有教室帧里 colp 都 ≥ 0.60。
    """
    colps = sc.get("colp")
    if not colps or r_idx >= len(colps):
        return [(rx0, ry0, rx1, ry1)]
    cls_mask = ~is_ppt
    if not cls_mask.any():
        return [(rx0, ry0, rx1, ry1)]
    c_cls = colps[r_idx][cls_mask]
    if c_cls.shape[0] == 0 or c_cls.shape[1] < 20:
        return [(rx0, ry0, rx1, ry1)]
    # 仅取低分位（25%）：固定竖框在所有帧都是非板面，临时银幕/老师走动会被滤掉
    p25 = np.percentile(c_cls, 25, axis=0)
    runs = [(a, b) for a, b in _runs(p25 < 0.60) if (b - a) >= 0.25 * len(p25)]
    if len(runs) >= 2:
        return [(rx0 + a, ry0, rx0 + b, ry1) for a, b in runs]
    return [(rx0, ry0, rx1, ry1)]


def _trim_bright_screen_edges(rect: list[int], gray_seg: np.ndarray) -> list[int] | None:
    """裁掉黑板框左右两侧可能侵入的亮白投影银幕（及顶部亮白墙），只保留纯净黑板区域。"""
    if gray_seg is None or gray_seg.size == 0:
        return rect
    x0, y0, x1, y1 = rect
    gx0, gy0 = max(0, x0 // GRID), max(0, y0 // GRID)
    gx1, gy1 = min(gray_seg.shape[2], -(-x1 // GRID)), min(gray_seg.shape[1], -(-y1 // GRID))
    if gx1 <= gx0 + 4 or gy1 <= gy0 + 4:
        return rect
    sub = gray_seg[:, gy0:gy1, gx0:gx1]
    # 每列的亮白占比（降下的投影银幕 gray > 145）
    col_bright = (sub > 145).mean(axis=(0, 1))
    dark_runs = _runs(col_bright < 0.45)
    if not dark_runs:
        return None
    # 取最宽的暗底黑板连续列段（去掉左/右侧亮银幕）
    ca, cb = max(dark_runs, key=lambda ab: ab[1] - ab[0])
    if (cb - ca) < max(8, int(0.35 * (gx1 - gx0))):
        return None
    # 在选中的黑板列段内收紧上下白墙边（row_mean > 150 的亮条裁掉）
    sub_c = sub[:, :, ca:cb]
    row_mean = np.median(sub_c, axis=(0, 2))
    row_runs = _runs(row_mean <= 150.0)
    if row_runs:
        ra, rb = max(row_runs, key=lambda ab: ab[1] - ab[0])
        if (rb - ra) >= max(4, int(0.50 * (gy1 - gy0))):
            y0 = (gy0 + ra) * GRID
            y1 = (gy0 + rb) * GRID
    nx0 = (gx0 + ca) * GRID
    nx1 = (gx0 + cb) * GRID
    if nx1 - nx0 < int(0.15 * WS) or y1 - y0 < int(0.08 * (gray_seg.shape[1] * GRID)):
        return None
    return [int(nx0), int(y0), int(nx1), int(y1)]


def paginate_pip_video(cal: dict, sc: dict) -> list[dict]:
    """画中画 PiP PPT + 教室辅助板书课的统一分页流程：
    1. PPT 直接展示段：屏蔽画中画小窗内的教师/学生走动后跑 slide_pages，输出整幅 PPT + pip_box（渲染时抹除小窗）；
    2. 教室板书段：先按固定竖缝拆开并排双黑板，再对每块子板逐帧过滤「银幕降下覆盖」与「电脑桌面」，
       只在黑板实际露出时段跑 board_pages，并裁掉侧边侵入的亮银幕/白墙，只保留纯净黑板融帧。
    """
    t = sc["t"]
    n = len(t)
    gray = sc.get("gray")
    if n == 0 or gray is None:
        return []
    _, gh, gw = gray.shape
    W, H = cal["size"]
    s = WS / float(W)
    hs = int(round(H * s))
    sx, sy = gw / float(W), gh / float(H)
    pip_box = cal.get("pip_box")
    # 分栏录屏与教室交替时，黑板 ROI 仅适用于教室段。
    sidebar = cal.get("ppt_layout") == "sidebar"
    is_ppt = layout_modes(cal, sc) if sidebar else classify_pip_frames(cal, sc)
    slide_width = int(round(cal["sidebar_width"] * s)) if sidebar else WS
    pages: list[dict] = []

    # ── 1. PPT 直接展示段 ──
    ppt_runs = [(a, b) for a, b in _runs(is_ppt)
                if b - a >= 2 and float(t[b - 1] - t[a]) >= SLIDE_MIN_PAGE_S]
    if ppt_runs:
        dark_masked = sc["dark"].copy()
        gray_masked = gray.copy()
        if pip_box is not None:
            px0 = max(0, int(np.floor(pip_box[0] * sx)) - 1)
            py0 = max(0, int(np.floor(pip_box[1] * sy)) - 1)
            px1 = min(gw, int(np.ceil(pip_box[2] * sx)) + 1)
            py1 = min(gh, int(np.ceil(pip_box[3] * sy)) + 1)
            dark_masked[:, py0:py1, px0:px1] = 0
            gray_masked[:, py0:py1, px0:px1] = 220
        # 底部 5% 水印/任务栏也屏蔽，避免滚动时钟/字幕干扰翻页稳定性
        dark_masked[:, int(gh * 0.95):, :] = 0
        sc_ppt = dict(sc, dark=dark_masked, gray=gray_masked, occ=np.zeros_like(sc["occ"]))
        ppt_roi_id = len(cal["rois"]) + 10
        for a, b in ppt_runs:
            slot = {"roi": ppt_roi_id, "band": 0, "i0": a, "i1": b, "rect": [0, 0, slide_width, hs]}
            for p in slide_pages(slot, sc_ppt):
                if p.get("cells", 0) < MIN_PAGE_CELLS:
                    continue
                p["mode"] = "ppt"
                if pip_box is not None:
                    p["pip_box"] = list(pip_box)
                pages.append(p)

    # ── 2. 教室板书辅助书写段（严格去银幕、去同学、去小窗，只留黑板）──
    if cal.get("has_blackboard", True):
        nb = sc.get("nb")
        panel_id = 0
        for r_idx, r_box in enumerate(cal["rois"]):
            rx0 = max(0, int(round(r_box[0] * s)))
            ry0 = max(0, int(round(r_box[1] * s)))
            rx1 = min(WS, int(round(r_box[2] * s)))
            ry1 = min(hs, int(round(r_box[3] * s)))
            if rx1 - rx0 < int(0.15 * WS) or ry1 - ry0 < int(0.10 * hs):
                continue
            subpanels = _split_classroom_subpanels(r_idx, rx0, ry0, rx1, ry1, sc, is_ppt)
            for px0, py0, px1, py1 in subpanels:
                cur_roi = panel_id
                panel_id += 1
                gx0, gy0 = max(0, px0 // GRID), max(0, py0 // GRID)
                gx1, gy1 = min(gw, -(-px1 // GRID)), min(gh, -(-py1 // GRID))
                if gx1 <= gx0 + 2 or gy1 <= gy0 + 2:
                    continue
                sub_g = gray[:, gy0:gy1, gx0:gx1]
                dark_frac = (sub_g < 145).mean(axis=(1, 2))
                mean_g = sub_g.mean(axis=(1, 2))
                # 只有非 PPT 帧、该子黑板未被亮白银幕盖住、且呈现黑板底色（非电脑桌面）才算露出
                exposed = (~is_ppt) & (dark_frac >= 0.60) & (mean_g <= 140.0)
                if nb is not None:
                    board_frac = (nb[:, gy0:gy1, gx0:gx1] < STATIC_NB).mean(axis=(1, 2))
                    exposed &= (board_frac >= 0.35)
                if len(exposed) > 5:
                    for _ in range(2):
                        pad = np.r_[exposed[0], exposed, exposed[-1]]
                        exposed = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
                for a, b in _runs(exposed):
                    if b - a < 4 or float(t[b - 1] - t[a]) < 3.0:
                        continue
                    trimmed = _trim_bright_screen_edges([px0, py0, px1, py1], gray[a:b])
                    if trimmed is None:
                        continue
                    bb_slot = {"mixed": True, "roi": cur_roi, "band": 0, "i0": a, "i1": b, "rect": trimmed}
                    for p in board_pages(bb_slot, sc):
                        p["mode"] = "classroom"
                        p["valid_range"] = [a, b]
                        rw = max(1, p["rect"][2] - p["rect"][0])
                        rh = max(1, p["rect"][3] - p["rect"][1])
                        if rh / rw >= 0.55:
                            for q in split_classroom_page(p):
                                if not is_blank_split_panel(q, sc):
                                    pages.append(q)
                        else:
                            pages.append(p)
    return pages


def _sidebar_gaps(cal, sc, pages):
    """亮底分栏课的黑板轨迹可能中断。只在未覆盖的稳定投影段重做全页分页。"""
    if (cal.get("ppt_layout") != "sidebar" or not cal.get("sidebar_width")
            or sc.get("gray") is None or not any(p.get("mode") == "ppt" for p in pages)):
        return []
    t = sc["t"]
    gaps = layout_modes(cal, sc)
    if gaps is None or gaps.mean() < .25:
        return []
    for p in pages:
        gaps[p["i0"]:p["i1"] + 1] = False
    w, h = cal["size"]
    width, height = round(cal["sidebar_width"] * WS / w), round(h * WS / w)
    cols = min(sc["gray"].shape[2], (width + GRID - 1) // GRID)
    rows = int(sc["gray"].shape[1] * .95)
    found = []
    for a, b in _runs(gaps):
        if t[b - 1] - t[a] < SLIDE_MIN_PAGE_S:
            continue
        # 只复制缺口，忽略任务栏、右侧教室视频以及不适用于课件的遮挡掩码。
        dark = sc["dark"][a:b, :rows, :cols]
        gray = sc["gray"][a:b, :rows, :cols]
        local = dict(t=t[a:b], gray=gray, dark=dark, occ=np.zeros_like(dark))
        slot = dict(roi=len(cal["rois"]) + 10, band=0, i0=0, i1=b-a, rect=[0,0,width,height])
        for p in slide_pages(slot, local):
            # 末帧可能已翻页。取翻页前最后一个稳定状态，避开瞬时过渡。
            lo, hi = p["i0"], p["i1"] + 1
            ink = (dark[lo:hi] >= INK_STRONG).sum(axis=(1,2))
            if len(ink) < 3 or np.median(ink) < MIN_PAGE_CELLS:
                continue
            stable = np.flatnonzero((ink[1:-1] >= .8 * np.median(ink))
                                    & (np.abs(ink[2:] - ink[1:-1]) <= .08 * ink[1:-1])
                                    & (np.abs(ink[:-2] - ink[1:-1]) <= .08 * ink[1:-1]))
            if not len(stable):
                continue
            pick = lo + int(stable[-1]) + 1
            sig = dark[pick] >= INK_STRONG
            if (t[a+pick] - t[a+lo] < SLIDE_MIN_PAGE_S or gray[pick].mean() < SLIDE_BRIGHT
                    or sig.sum() < MIN_PAGE_CELLS):
                continue
            # 轨迹抖动造成的同页短缺口不用补，返讲仍保留。
            if any(0 <= k < len(t) and (sig & (sc["dark"][k, :rows, :cols] < INK_STRONG)).sum()
                   <= .03 * sig.sum() for k in (a-1,b)):
                continue
            p.update(i0=a+lo, i1=a+pick, t1=float(t[a+pick]), mode="ppt",
                     grid=sig, cells=int(sig.sum()))
            found.append(p)
    return found


def paginate(cal: dict, sc: dict) -> list[dict]:
    mixed = (cal.get("ppt_layout") == "sidebar" and cal.get("sidebar_width")
             and cal["med"][0] < 160 and sc.get("gray") is not None)
    if cal.get("ppt_layout") == "pip" or mixed:
        pages = paginate_pip_video(cal, sc)
        if mixed and not any(p.get("mode") == "ppt" for p in pages):
            pages = []  # 没有稳定课件时沿用普通分页
        else:
            pages.sort(key=lambda p: (p["t1"], p["roi"], p["band"]))
            return pages
    pages = []
    for slot in slots_of(cal, sc):
        pages += paginate_slot(dict(slot, mixed=bool(cal.get("has_ppt"))), sc)
    pages = apply_layout_modes(cal, sc, pages)
    pages.extend(_sidebar_gaps(cal, sc, pages))
    pages.sort(key=lambda p: (p["roi"], p["t1"], p["band"]))
    return pages

