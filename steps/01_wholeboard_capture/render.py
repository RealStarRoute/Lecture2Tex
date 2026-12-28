"""阶段 ①-4：内容去重、多视角无痕精修渲染、内存态幕布过滤与 boards.json 写出。"""
from __future__ import annotations

import gc
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate import erase_pip_region
from paginate import paginate
from scan_config import (
    EARLIER_MARGIN, GRID, INSET, INK_STRONG, LOST_STRIPS, LOW_SEEN,
    LOW_SEEN_MAX_LOST, MAX_LOST, MAX_VIEWS, MIN_STROKE_FRAC, OCC_ON, OCC_PAD,
    STATIC_NB, STROKE_BORDER,
)
from scanner import Feat, _resolve_batch_size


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


def _vertical_offsets(a, b, dx):
    """一次互相关求正反两个方向各自最先达到峰值的位移。"""
    ha, wa = a.shape
    hb, wb = b.shape
    lo, hi = max(0, dx), min(wa, dx + wb)
    if hi <= lo:
        return 1 - hb, 1 - ha
    size = cv2.getOptimalDFTSize(ha + hb - 1)
    # 按列分批，限制 4K 源的临时内存。输入是二值掩码，双精度卷积后取最近整数。
    freq = np.zeros(size, dtype=np.float64)
    cols = min(256, hi-lo)
    block = np.zeros((cols, size), np.float64)
    for x in range(lo, hi, cols):
        count = min(cols, hi-x)
        col = block[:count]
        col[:, :ha] = a[:, x:x+count].T
        col[:, ha:] = 0
        aa = cv2.dft(col, flags=cv2.DFT_ROWS)
        col[:, :hb] = b[::-1, x-dx:x-dx+count].T
        col[:, hb:] = 0
        bb = cv2.dft(col, flags=cv2.DFT_ROWS)
        freq += cv2.mulSpectrums(aa, bb, cv2.DFT_ROWS).sum(0)
    scores = cv2.idft(freq.reshape(1, -1), flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    # 交换两图并反转水平位移时，纵向交集序列恰好反序。并列峰值不能简单取负。
    values = scores[0, :ha+hb-1]
    count = np.rint(values)
    if (not np.isfinite(values).all() or np.max(np.abs(values-count)) > 1e-4
            or count.min() < 0 or count.max() > min(ha, hb) * (hi-lo)):
        # 二值交集必须为整数。异常 FFT 输出不传播给另一方向，直接以整数核算。
        count = np.zeros(ha+hb-1, dtype=np.int64)
        for x in range(lo, hi):
            count += np.correlate(a[:, x].astype(np.int64), b[:, x-dx].astype(np.int64), "full")
    return int(np.argmax(count)) + 1 - hb, int(np.argmax(count[::-1])) + 1 - ha


def _vertical_offset(a, b, dx):
    return _vertical_offsets(a, b, dx)[0]


def lost_frac(sa: np.ndarray, sb: np.ndarray, dx: int = 0, *, reject_above=None,
              _offset=_vertical_offset) -> float | None:
    """a 的笔画有多大比例**不在** b 里（0 = a ⊆ b）。

    机位固定、都是原分辨率裁图：同一块板在两张图里只差一个纵向位移（板被推走/被遮住
    一部分），横向位移 dx 由两张图的裁框给定。先在 1/2 分辨率上搜纵向位移，再在原分辨率
    ±8px 内细化；a 的笔画落在 b 画面外的算丢。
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
        return int(np.count_nonzero(A[y0:y1, x0:x1] & B[y0 - dy:y1 - dy, x0 - ddx:x1 - ddx]))

    # 粗搜纵向位移：1/2 分辨率、b 不膨胀（膨胀后密集页对谁都「差不多对得上」，峰不尖）
    q = 2
    As = cv2.resize(sa.astype(np.uint8), (wa // q, ha // q), interpolation=cv2.INTER_AREA) > 0
    Bs = cv2.resize(sb.astype(np.uint8), (wb // q, hb // q), interpolation=cv2.INTER_AREA) > 0
    if min(As.size, Bs.size) >= 65536:
        best = q * _offset(As, Bs, dx // q)
    else:
        best = q * max(range(-(Bs.shape[0] - 1), As.shape[0]),
                       key=lambda dy: hits(dy, dx // q, As, Bs))
    if reject_above is not None:
        # 合并全部 ±8px 搜索窗口，只作命中数上界；连上界都不达标才提前拒绝。
        union = cv2.dilate(bd, np.ones((17, 17), np.uint8))
        # B 的边界外也能被平移后带入视野，不能把这些边缘算作必丢。
        y0, y1 = max(0,best), min(ha,best+hb)
        x0, x1 = max(0,dx), min(wa,dx+wb)
        if y1 > y0 and x1 > x0:
            missing = np.count_nonzero(sa[y0:y1,x0:x1] &
                (union[y0-best:y1-best,x0-dx:x1-dx] == 0))
            if 1.0 - (na - missing) / na > reject_above:
                return None
    # 板上下移动后透视略有变化（横向比例差一点），整张图一个位移对不齐：
    # 分竖条，各自在全局位移附近 ±8px 微调
    B = bd > 0
    got = 0
    for c in range(LOST_STRIPS):
        c0, c1 = c * wa // LOST_STRIPS, (c + 1) * wa // LOST_STRIPS
        # 只遍历非补零区。条内 x 对应原图 x+c0，故 B 的相对偏移减去 c0。
        strip = sa[:, c0:c1]
        if not strip.any():
            continue
        got += max(hits(best + dy, dx + ddx - c0, strip, B)
                   for dy in range(-8, 9, 2) for ddx in range(-8, 9, 2))
    return 1.0 - got / na


def _merge_time_spans(spans: list[tuple[float, float]], gap: float = 2.0) -> list[list[float]]:
    """排序并合并重叠或相邻（间隔 ≤ gap 秒）的时间段。"""
    clean = sorted((float(a), float(b)) for a, b in spans if b >= a)
    if not clean:
        return []
    merged = [[round(clean[0][0], 3), round(clean[0][1], 3)]]
    for a, b in clean[1:]:
        if a <= merged[-1][1] + gap:
            merged[-1][1] = round(max(merged[-1][1], b), 3)
        else:
            merged.append([round(a, 3), round(b, 3)])
    return merged


def _dedup_core(
    pages: list[dict],
    S: list[np.ndarray],
    seen: list[float],
    img_widths: list[int],
) -> list[int]:
    """去重核心逻辑（接收已提取的笔画网格、可见率与图像宽度，便于低内存流式渲染复用）。"""
    n = [int(m.sum()) for m in S]
    N = len(pages)
    keep = [n[i] >= MIN_STROKE_FRAC * S[i].size for i in range(N)]
    for i in range(N):
        if not keep[i]:
            pages[i]["dup_of"] = -1                                     # 空板
    cache: dict[tuple[int, int], float] = {}
    offsets: dict[tuple[int, int, int], int] = {}

    def lost(i: int, j: int, reject_above=None) -> float:
        if (i, j) not in cache:
            if pages[i].get("cause") == "slide" or pages[j].get("cause") == "slide":
                # 幻灯片没有黑板推拉造成的纵向位移；直接比较内容网格。
                # 允许上下 ±2 格的小位移，容忍投影轻微抖动。
                a, b = S[i].astype(bool, copy=False), S[j].astype(bool, copy=False)
                same_size = a.shape == b.shape
                if not same_size:
                    b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]),
                                   interpolation=cv2.INTER_NEAREST) > 0
                # 零填充不产生交集。直接比较重叠行，避免反复分配整页位图和求和。
                inter = np.count_nonzero(a & b)
                for off in (1, 2):
                    inter = max(inter, np.count_nonzero(a[off:] & b[:-off]),
                                np.count_nonzero(a[:-off] & b[off:]))
                cache[i, j] = 1.0 - inter / max(1, np.count_nonzero(a))
                if same_size:
                    cache[j, i] = 1.0 - inter / max(1, np.count_nonzero(b))
            else:
                def offset(a, b, shift):
                    # 按实际粗搜位移匹配。奇数像素下，反向整除得到的值未必等于 -shift。
                    cached = offsets.pop((i, j, shift), None)
                    if cached is not None:
                        return cached
                    forward, reverse = _vertical_offsets(a, b, shift)
                    # 只保存待用的反向位置，长课限制额外内存。未命中时仍做完整搜索。
                    if len(offsets) < 16384 and (j, i) not in cache:
                        offsets[j, i, -shift] = reverse
                    return forward

                dx = int(round((pages[j]["rect"][0] - pages[i]["rect"][0]) * img_widths[i]
                               / max(1, pages[i]["rect"][2] - pages[i]["rect"][0])))
                ratio = lost_frac(S[i], S[j], dx, reject_above=reject_above, _offset=offset)
                if ratio is None:
                    return 1.0  # 只对当前阈值有效，不能缓存为精确比例
                cache[(i, j)] = ratio
        return cache[(i, j)]

    def better(j: int, i: int) -> bool:
        """B=j 能代替 A=i 吗。

        板书越写越多：同一块板上更晚的那份通常更全，而它新写的字常被还站在板前的
        老师挡着（只按看清的区域比，看不出来）。所以更早的 B 要吞掉更晚的 A，必须
        明显更全；拿不准就两份都留。
        """
        limit = MAX_LOST if seen[i] >= LOW_SEEN else LOW_SEEN_MAX_LOST
        lij = lost(i, j, limit)
        # 大半被人挡着、填了底色的页：露出来的那点字只要基本都在别的页里就不留
        # （data/7：老师整段站在板前写，这一页几乎全是底色；完整版在板推走后另有一张）
        if lij > limit:
            return False
        lji = lost(j, i)
        if lji <= MAX_LOST:                                 # 互相包含 = 同一页（推拉前后）：
            return (seen[j], n[j], j) > (seen[i], n[i], i)  # 留看得最清的那份
        if pages[j]["t1"] >= pages[i]["t1"]:
            return lji > lij
        return lji >= lij + EARLIER_MARGIN

    # better 只依赖原始页对。删除一页只会减少候选，幸存页之间的失败比较无需重做。
    for i in sorted(range(N), key=lambda k: n[k]):
        if not keep[i]:
            continue
        for j in range(N):
            if i == j or not keep[j] or pages[i]["roi"] != pages[j]["roi"]:
                continue
            if pages[i].get("mode") != pages[j].get("mode"):
                continue                      # PPT 页与全教室页互不去重
            # 左右并排独立黑板（水平区间完全不重叠）互不去重
            if (pages[i]["rect"][2] <= pages[j]["rect"][0]
                    or pages[j]["rect"][2] <= pages[i]["rect"][0]):
                continue
            if n[j] < 0.7 * n[i]:
                continue
            if better(j, i):
                keep[i] = False
                pages[i]["dup_of"] = j
                pages[i]["dup_lost"] = round(lost(i, j), 3)
                break
    kept = [i for i, k in enumerate(keep) if k]
    # 合并被去重归并页的时间窗口到最终保留页，避免下游 ⑤ 语音对齐丢失早先讲解时段
    grouped: dict[int, list[tuple[float, float]]] = {
        k: [(pages[k]["t0"], pages[k]["t1"])] for k in kept
    }
    for i in range(N):
        if keep[i]:
            continue
        cur = pages[i].get("dup_of")
        seen_chain: set[int] = set()
        while isinstance(cur, int) and cur >= 0 and not keep[cur] and cur not in seen_chain:
            seen_chain.add(cur)
            cur = pages[cur].get("dup_of")
        if isinstance(cur, int) and cur in grouped:
            grouped[cur].append((pages[i]["t0"], pages[i]["t1"]))
    for k in kept:
        pages[k]["time_spans"] = _merge_time_spans(grouped[k])
    return kept


def dedup(
    pages: list[dict],
    imgs: list[np.ndarray],
    valids: list[np.ndarray],
    *,
    precomputed: tuple[list[np.ndarray], list[float], list[int]] | None = None,
) -> list[int]:
    """空板丢掉；同一 ROI 里页 A ⊆ 页 B（B 更全）→ 丢 A。返回保留页的下标。

    推拉前后的同一页、板被遮住时的局部视图、擦到一半的残留，都是别的页的子集。
    宁可多留不可漏：A 只在「A 的字都在 B 里」且「B 比 A 多出来的不少于 A 比 B 多出来的」
    时才丢（两份几乎一样时，留看清像素更多的那份）。笔画数不能直接比——人身上的亮边、
    被挡住没补上的地方都会让它失真。
    """
    if precomputed is not None:
        S, seen, img_widths = precomputed
        return _dedup_core(pages, S, seen, img_widths)
    # 幻灯片不能按粉笔的亮笔画去重：白底黑字时 tophat 基本为空，动画中间态
    # 因而会被当成不同页。幻灯片直接使用分页时保存的暗色内容网格。
    S = [p.get("grid") if p.get("cause") == "slide" and p.get("grid") is not None
         else strokes(im, v) for p, im, v in zip(pages, imgs, valids)]
    seen = [float(v.mean()) for v in valids]
    img_widths = [int(im.shape[1]) for im in imgs]
    return _dedup_core(pages, S, seen, img_widths)




def pick_views(page: dict, sc: dict) -> list[int]:
    """智能多帧选帧：优先选最新且遮挡最少的干净底帧，再选人物移开最远的帧补齐遮挡区。

    改进要点：
    1. 排除板框/白墙等永久非板面网格（static_grid），避免把白墙误当成永远补不齐的遮挡；
    2. 截止时刻 i1 往往正好是老师走上前准备擦板或学生经过的瞬间；在擦前近邻窗口内
       若存在几乎相同字迹但动态遮挡明显更少的帧，优先以其为底帧（同时保留 i1 补新字）；
    3. 补洞时按「与待补区域距离最远（减少人物阴影/手臂边缘侵入）」贪心挑选，不再只退 2 秒；
    4. 若本页时间窗极短且仍有大块遮挡，允许向紧邻前后未擦除帧借景补洞。
    """
    x0, y0, x1, y1 = page["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    n_total = len(sc["t"])
    i0 = max(0, min(int(page["i0"]), n_total - 1))
    i1 = max(i0, min(int(page["i1"]), n_total - 1))
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)

    # 识别本页时间段内的静态非板面区域（板框、白墙、横梁），不纳入待补遮挡
    nb_slice = sc.get("nb")
    if nb_slice is not None and len(nb_slice) > i1:
        nb_seg = nb_slice[i0:i1 + 1, gy0:gy1, gx0:gx1]
        static_grid = np.median(nb_seg, axis=0) >= STATIC_NB
    else:
        static_grid = np.zeros((gy1 - gy0, gx1 - gx0), bool)
    board_area = ~static_grid
    if int(board_area.sum()) < 8:
        board_area = np.ones((gy1 - gy0, gx1 - gx0), bool)
    board_cells = int(board_area.sum())

    # 只对候选帧做阈值判断，避免为每页分配两份整节课的布尔数组。
    occ_arr = sc["occ"][:, gy0:gy1, gx0:gx1]
    ink_arr = sc["ink"][:, gy0:gy1, gx0:gx1]

    def _occ(idx: int) -> np.ndarray:
        return (cv2.dilate((occ_arr[idx] >= OCC_ON).astype(np.uint8), k3) > 0) & board_area

    def _occ_wide(idx: int) -> np.ndarray:
        return (cv2.dilate((occ_arr[idx] >= OCC_ON).astype(np.uint8), k5) > 0) & board_area

    # 1. 在近邻完成态窗口内挑选最干净的底帧（避免拿正在擦板/人挡正中的 i1 当唯一底帧）
    base = i1
    occ_i1 = _occ(i1)
    occ_i1_cnt = int(occ_i1.sum())
    if occ_i1_cnt > max(4, int(0.02 * board_cells)) and i1 > i0:
        near_lo = max(i0, i1 - 25)
        best_idx = i1
        best_occ = occ_i1_cnt
        ink_i1 = ink_arr[i1] >= INK_STRONG
        for k in range(i1 - 1, near_lo - 1, -1):
            ok_occ = _occ(k)
            cnt = int(ok_occ.sum())
            if cnt >= best_occ:
                continue
            # 校验 k 帧在双方都可见的区域上几乎包含了 i1 的全部字迹
            vis_both = board_area & ~occ_i1 & ~ok_occ
            ref_ink = ink_i1 & vis_both
            ref_n = int(ref_ink.sum())
            if ref_n >= 10:
                missing = int((ref_ink & (ink_arr[k] < INK_STRONG)).sum())
                if missing > max(6, int(0.05 * ref_n)):
                    continue
            best_occ = cnt
            best_idx = k
        if best_occ < int(0.8 * occ_i1_cnt):
            base = best_idx

    views: list[int] = [base]
    need = board_area & _occ(base)
    # 若换了更早的干净底帧，但 i1 上可能多写了局部新字，把 i1 放进次优先视图以补齐新字
    if base != i1 and (need & ~occ_i1).sum() >= 4:
        views.append(i1)
        need &= occ_i1

    # 2. 在 [i0, i1] 内按「净增益最大 + 尽量远离人物边缘（k5 无遮挡）」贪心选补洞帧
    min_gain = max(4, int(0.005 * board_cells))
    used = set(views)
    # 采样候选池（过长段落按步长抽样，保证速度且覆盖全段）
    span = i1 - i0 + 1
    step = 1 if span <= 180 else max(1, span // 180)
    cand_pool = list(range(i1, i0 - 1, -step))
    if i0 not in cand_pool:
        cand_pool.append(i0)

    while need.any() and len(views) < MAX_VIEWS:
        best_k = None
        best_score = (0, 0, -10**9)
        for k in cand_pool:
            if k in used:
                continue
            ok_occ = _occ(k)
            gain = int((need & ~ok_occ).sum())
            if gain < min_gain:
                continue
            # 优先人物离待补区更远（k5 也不沾边，阴影更少）且时间离 base 更近的帧
            clean_gain = int((need & ~_occ_wide(k)).sum())
            recency = -abs(k - base)
            score = (clean_gain, gain, recency)
            if score > best_score:
                best_score = score
                best_k = k
        if best_k is None:
            break
        views.append(best_k)
        used.add(best_k)
        need &= _occ(best_k)

    # 3. 兜底：若本页窗口很短且仍有较多未覆盖板面，从紧邻前后未擦除帧借景补洞
    if int(need.sum()) >= max(8, int(0.02 * board_cells)) and len(views) < MAX_VIEWS:
        ref_ink_base = ink_arr[base] >= INK_STRONG
        occ_base = _occ(base)
        v_lo, v_hi = page.get("valid_range") or (0, n_total)
        v_lo = max(0, int(v_lo))
        v_hi = min(n_total, int(v_hi))
        extra_cands = list(range(max(v_lo, i0 - 1), max(v_lo - 1, i0 - 31), -2))
        extra_cands += list(range(min(v_hi - 1, i1 + 1), min(v_hi, i1 + 21), 2))
        extra_cands = [k for k in extra_cands if v_lo <= k < v_hi]
        for k in extra_cands:
            if k in used or not need.any() or len(views) >= MAX_VIEWS:
                break
            ok_occ = _occ(k)
            gain = int((need & ~ok_occ).sum())
            if gain < min_gain:
                continue
            vis_both = board_area & ~occ_base & ~ok_occ
            ref_n = int((ref_ink_base & vis_both).sum())
            if ref_n >= 15:
                lost = int((ref_ink_base & vis_both & (ink_arr[k] < INK_STRONG)).sum()) / ref_n
                if lost > 0.12:
                    continue
            views.append(k)
            used.add(k)
            need &= ok_occ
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


def _match_exposure(src: np.ndarray, dst: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """将补洞源帧 src 的亮度/色偏对齐到底帧 dst，消除自动曝光波动导致的拼缝残影。"""
    if int(ref_mask.sum()) < 400:
        return src
    s_px = src[ref_mask].astype(np.float32)
    d_px = dst[ref_mask].astype(np.float32)
    s_med = np.median(s_px, axis=0)
    d_med = np.median(d_px, axis=0)
    gain = np.clip((d_med + 8.0) / (s_med + 8.0), 0.84, 1.20)
    # 轻微偏置补偿暗部漂移
    adj = src.astype(np.float32) * gain
    return np.clip(adj, 0, 255).astype(np.uint8)


def _blend_patch(out: np.ndarray, src: np.ndarray, take: np.ndarray, feather: int = 9) -> None:
    """将 src[take] 羽化融合进 out：内部 100% 保持清晰笔画，仅边界数像素平滑过渡去拼缝。"""
    if not take.any():
        return
    if feather <= 1:
        out[take] = src[take]
        return
    # 仅在 take 区域的外接框内做小半径羽化，兼顾速度与画质
    ys, xs = np.where(take)
    h, w = take.shape
    r = feather
    y0, y1 = max(0, int(ys.min()) - r), min(h, int(ys.max()) + r + 1)
    x0, x1 = max(0, int(xs.min()) - r), min(w, int(xs.max()) + r + 1)
    sub_mask = take[y0:y1, x0:x1].astype(np.float32)
    # 先对 mask 略微扩张 2px 使过渡带落在已填充/待填充交界处，再高斯羽化
    k = 2 * (r // 2) + 1
    alpha = cv2.GaussianBlur(sub_mask, (k, k), 0)
    # 保证核心区域严格为 1.0，不让底帧里的人影渗出来
    eroded = cv2.erode(sub_mask, np.ones((3, 3), np.uint8), iterations=1)
    alpha = np.where(eroded > 0.5, 1.0, np.where(sub_mask > 0.5, np.maximum(alpha, 0.5), alpha * 0.5))
    a3 = alpha[..., None]
    blended = out[y0:y1, x0:x1].astype(np.float32) * (1.0 - a3) + src[y0:y1, x0:x1].astype(np.float32) * a3
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def _estimate_shift(
    src: np.ndarray,
    dst: np.ndarray,
    ref_mask: np.ndarray,
    *,
    max_shift: float = 36.0,
) -> tuple[float, float, bool]:
    """用相位相关估计补洞源帧 src 相对底帧 dst 的平移量 (dx, dy)。

    返回 (dx, dy, usable)：
    - 将 src 平移 (+dx, +dy) 即可与 dst 对齐；
    - 若共同可见区纹理足够且位移超过 max_shift（推拉黑板被推走较远），usable=False 跳过该帧防止重影。
    """
    h, w = dst.shape[:2]
    if h < 48 or w < 48 or int(ref_mask.sum()) < 600:
        return 0.0, 0.0, True
    gs = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gd = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 高通滤波：对齐粉笔笔画/板边纹理，忽略缓慢光照与曝光漂移
    hs = gs - cv2.GaussianBlur(gs, (15, 15), 0)
    hd = gd - cv2.GaussianBlur(gd, (15, 15), 0)
    mask_f = ref_mask.astype(np.float32)
    hs *= mask_f
    hd *= mask_f
    if float(np.std(hs)) < 1.5 or float(np.std(hd)) < 1.5:
        return 0.0, 0.0, True
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(hs, hd, win)
    if resp < 0.12:
        return 0.0, 0.0, True
    dist = float(np.hypot(dx, dy))
    if dist < 0.75:
        return 0.0, 0.0, True
    if dist > max_shift:
        return float(dx), float(dy), False
    return float(dx), float(dy), True


def _warp_shift_img(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if dx == 0.0 and dy == 0.0:
        return img
    h, w = img.shape[:2]
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _warp_shift_mask(mask: np.ndarray, dx: float, dy: float, *, border_val: int = 1) -> np.ndarray:
    if dx == 0.0 and dy == 0.0:
        return mask
    h, w = mask.shape[:2]
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(
        mask.astype(np.uint8), M, (w, h),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val,
    )
    return warped > 0


def _dilate_crop(mask, kernel, rect):
    """对 0/1 掩码外扩后裁切；保留裁框外一圈源像素，不截断手臂和阴影。"""
    x0, y0, x1, y1 = rect
    ry, rx = kernel.shape[0] // 2, kernel.shape[1] // 2
    left, top = max(0, x0 - rx), max(0, y0 - ry)
    src = mask[top:y1 + ry, left:x1 + rx]
    crop = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    if not cv2.countNonZero(src):
        return np.zeros_like(src[crop], dtype=bool)
    if kernel.size < 1024:
        return cv2.dilate(src, kernel)[crop] > 0
    # 椭圆核与二值图的相关和为整数，至少命中一个像素即为膨胀。
    # 大核走 OpenCV 频域卷积，用半整数阈值隔离浮点误差。
    hits = cv2.filter2D(src, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    return hits[crop] > 0.5


def render_page(page: dict, views: list[int], frames: dict[int, np.ndarray], cal: dict,
                person: dict[int, np.ndarray] | None = None,
                sc: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """原分辨率无痕合成：干净底帧优先，被挡区域经平移配准+曝光对齐+羽化融合由其他帧补齐。

    1. 第一轮用外扩人形+颜色掩码（含人影/手臂安全边）补齐主区域，并在粘贴前估计推拉黑板
       微小位移、匹配曝光与边界羽化，消除推拉重影、硬拼缝和半透明暗影；
    2. 第二轮用未外扩人形掩码 + 5px 边界保护从真实帧恢复安全边像素；
    3. 全部帧均不可见的像素保留观测原图，绝不涂抹纯色人影块。
    返回 (图, 看清过的像素掩码)。
    """
    feat = Feat(cal)
    s = 1.0 / feat.s
    H, W = frames[views[0]].shape[:2]
    x0, y0, x1, y1 = [int(round(v * s)) for v in page["rect"]]
    y0, y1 = max(0, y0 + INSET), min(H, y1 - INSET)
    x0, x1 = max(0, x0 + INSET), min(W, x1 - INSET)
    pad = max(18, int(round(max(OCC_PAD, 0.018) * W)))
    pad_per = max(24, int(round(0.026 * W)))
    kpad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    kpad_per = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_per + 1, 2 * pad_per + 1))
    static = (static_mask(page, sc, (H, W), (x0, y0, x1, y1), feat.s)
              if sc is not None else np.zeros((y1 - y0, x1 - x0), bool))

    out = None
    filled = None
    shifts: dict[int, tuple[float, float, bool]] = {}
    for i in views:
        f = frames[i]
        crop = f[y0:y1, x0:x1]
        _small, _board, _ink, blob, _g, _dark = feat.masks(f)
        occ = cv2.resize(blob.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        occ[y0:y1, x0:x1][static] = 0
        per = (person[i].astype(np.uint8) if person is not None and i in person
               else np.zeros((H, W), np.uint8))
        # 在整帧上外扩再裁：人在裁框外、手伸进来以及身体旁边的投射阴影也包进去
        rect = (x0, y0, x1, y1)
        per = _dilate_crop(per, kpad_per, rect)
        occ = _dilate_crop(occ, kpad, rect) | per
        if out is None:
            out, filled = crop.copy(), ~occ
            shifts[i] = (0.0, 0.0, True)
        else:
            ref0 = filled & ~occ & ~static
            dx, dy, usable = _estimate_shift(crop, out, ref0)
            shifts[i] = (dx, dy, usable)
            if not usable:
                continue
            if dx != 0.0 or dy != 0.0:
                crop = _warp_shift_img(crop, dx, dy)
                occ = _warp_shift_mask(occ, dx, dy, border_val=1)
            take = ~filled & ~occ
            if take.any():
                ref = filled & ~occ & ~static
                crop_adj = _match_exposure(crop, out, ref)
                _blend_patch(out, crop_adj, take, feather=9)
                filled |= take

    # 第二轮：用未外扩人形掩码 + 5px 安全边从真实帧恢复第一轮过度外扩掉的清晰字迹
    if person:
        guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for i in views:
            if i not in person:
                continue
            dx, dy, usable = shifts.get(i, (0.0, 0.0, True))
            if not usable:
                continue
            raw = cv2.dilate(person[i].astype(np.uint8), guard)[y0:y1, x0:x1] > 0
            crop = frames[i][y0:y1, x0:x1]
            if dx != 0.0 or dy != 0.0:
                crop = _warp_shift_img(crop, dx, dy)
                raw = _warp_shift_mask(raw, dx, dy, border_val=1)
            take = ~filled & ~raw
            if take.any():
                ref = filled & ~raw & ~static
                crop_adj = _match_exposure(crop, out, ref)
                _blend_patch(out, crop_adj, take, feather=5)
                filled |= take

    # 所有帧仍不可见的像素保留观测原图，绝不涂抹纯色块；filled=False 仍如实记录给 dedup
    return out, filled


def read_frames(video: str, cal: dict, t: np.ndarray, idx: list[int], *, threads=0) -> dict[int, np.ndarray]:
    """按时间顺序抽取关键帧：相邻间隔 <= 5s 时用 grab() 顺序步进，避免长 GOP 反复 seek 重解。"""
    cap = None
    if threads and hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(video)
    fps = float(cal["fps"])
    step_limit = max(1, int(round(5.0 * fps)))
    cur_pos = -1
    out = {}
    for i in sorted(set(idx)):
        target = int(round(float(t[i]) * fps))
        if 0 <= cur_pos <= target and (target - cur_pos) <= step_limit:
            grabbed_ok = True
            while cur_pos < target:
                if not cap.grab():
                    grabbed_ok = False
                    break
                cur_pos += 1
            if not grabbed_ok:
                break
            ok, f = cap.read()
            cur_pos += 1
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, f = cap.read()
            cur_pos = target + 1
        if ok:
            out[i] = f
    cap.release()
    return out


def _load_screen_filter():
    """加载 eval/filter_screen_boards.py 中的内存态幕布过滤函数。"""
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    if not (eval_dir / "filter_screen_boards.py").is_file():
        return None
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    import filter_screen_boards  # noqa: PLC0415
    return filter_screen_boards


def _find_screen_cls_model(override: str | None = None) -> Path | None:
    repo_root = Path(__file__).resolve().parents[2]
    cands = [
        override,
        os.environ.get("SCREEN_CLS_MODEL"),
        str(repo_root / "models" / "blackboard_cls.pt"),
        str(repo_root / "runs" / "cls" / "blackboard_v1" / "weights" / "best.pt"),
    ]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _resolve_render_max_frames() -> int:
    raw = os.environ.get("BOARDSCAN_RENDER_MAX_FRAMES", "").strip()
    if raw:
        try:
            return max(4, int(raw))
        except ValueError:
            pass
    return 24


def distinct_slides(rows, buffers):
    """同一视频帧被多条轨迹同时捕获时，只保留一份。返讲、不同时间窗和手写板不合并。"""
    unique_rows, unique_buffers = [], []
    seen = set()
    for row, buf in zip(rows, buffers, strict=True):
        if (row.get("mode") == "ppt" and row.get("time_spans")
                and row.get("rect") and row.get("t_picked") is not None):
            key = (row["t_picked"], row.get("t_start"), row.get("t_done"),
                   tuple(row["rect"]), tuple(map(tuple, row["time_spans"])), buf)
            if key in seen:
                continue
            seen.add(key)
        unique_rows.append(row)
        unique_buffers.append(buf)
    return unique_rows, unique_buffers


def _encode_png_fast(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return buf.tobytes()


def _decode_png(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("PNG 解码失败")
    return img


def _chunk_pages_by_frames(
    pages: list[dict],
    views: list[list[int]],
    max_frames: int,
) -> list[list[int]]:
    """按唯一帧数上限把待渲染页分成小批次，避免一次性把数百张 1080p 帧全部读进内存。"""
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_frames: set[int] = set()
    for idx, v in enumerate(views):
        v_set = set(v)
        if cur and len(cur_frames | v_set) > max_frames:
            chunks.append(cur)
            cur = [idx]
            cur_frames = set(v_set)
        else:
            cur.append(idx)
            cur_frames |= v_set
    if cur:
        chunks.append(cur)
    return chunks


def _frame_batches(video, cal, times, chunks, views, prefetch):
    """CPU 检测上一批时预读下一批。每次独立打开解码器，保留原始 seek 顺序。"""
    def read(chunk):
        ids = sorted({i for k in chunk for i in views[k]})
        raw = os.environ.get("BOARDSCAN_READERS", "1")
        readers = min(3, int(raw)) if raw in ("2", "3") else 1
        if readers > 1 and len(ids) >= 8:
            # 仅从原本就会 seek 的位置分割，保持每个 GOP 内的解码顺序。
            fps = float(cal["fps"])
            at = [round(float(times[i]) * fps) for i in ids]
            cuts = [k for k in range(1, len(ids)) if at[k]-at[k-1]-1 > round(5*fps)]
            if cuts:
                bounds = [0] + sorted({min(cuts, key=lambda k: abs(k - len(ids)*j/readers))
                                       for j in range(1, readers)}) + [len(ids)]
                with ThreadPoolExecutor(max_workers=readers) as pool:
                    parts = [pool.submit(read_frames, video, cal, times, ids[a:b], threads=3)
                             for a, b in zip(bounds, bounds[1:])]
                    try:
                        frames = {i: frame for part in parts for i, frame in part.result().items()}
                        if len(frames) == len(ids):
                            return frames
                    except cv2.error:
                        pass
        return read_frames(video, cal, times, ids)

    if not prefetch or len(chunks) < 2:
        for chunk in chunks:
            yield chunk, read(chunk)
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(read, chunks[0])
        for n, chunk in enumerate(chunks):
            frames = future.result()
            if n + 1 < len(chunks):
                future = pool.submit(read, chunks[n + 1])
            yield chunk, frames
            del frames


def _render_primary(video, cal, sc, out, det, progress, filter_screen, screen_cls_model):
    pages = paginate(cal, sc)
    # rect 无序（x1<=x0 或 y1<=y0）的页渲染是空图，写盘会崩——在读帧前直接过滤
    pages = [p for p in pages if p["rect"][2] > p["rect"][0] and p["rect"][3] > p["rect"][1]]
    views = []
    for p in pages:
        if p.get("mode") == "ppt":
            # PPT 只取“这一页放完”的那一帧原图，绝不做多帧补洞/合成：
            # 动画、翻页过渡会被拼成重影（s08/s10/s21 实测）。
            views.append([min(p["i1"], len(sc["t"]) - 1)])
        else:
            views.append(pick_views(p, sc))

    max_chunk_frames = _resolve_render_max_frames()
    chunks = _chunk_pages_by_frames(pages, views, max_chunk_frames)
    bs = _resolve_batch_size(det) if det is not None else 4
    feat = Feat(cal)
    scale = 1.0 / feat.s

    # 流式分批渲染：每批只驻留 <= max_chunk_frames 张原分辨率帧与对应人形掩码，
    # 渲染完成后立刻提取去重特征并将裁片无损压缩为内存 PNG 字节，峰值内存下降 70%+。
    ok_pages: list[dict] = []
    ok_views: list[list[int]] = []
    png_bufs: list[bytes] = []
    S: list[np.ndarray] = []
    seen_list: list[float] = []
    img_widths: list[int] = []

    processed = 0
    if progress:
        progress(0, len(pages))
    # 低内存档、超高清源不多驻留一组全分辨率帧。
    w, h = cal["size"]
    parallel = ((os.environ.get("L2T_CPU_ONLY") == "1" or os.getenv("BOARDSCAN_READERS") in ("2", "3"))
                and (os.cpu_count() or 1) >= 8
                and max_chunk_frames >= 24 and w * h * max_chunk_frames <= 1920 * 1080 * 24)
    batches = _frame_batches(video, cal, sc["t"], chunks, views, parallel)
    for chunk_idxs, frames in batches:
        person: dict[int, np.ndarray] = {}
        if det is not None:
            # 仅对非 PPT 教室页所用帧跑全分辨率人形检测，避免对全部 PPT 页白跑 YOLO
            cls_ids = sorted({
                i for k in chunk_idxs
                if pages[k].get("mode") != "ppt"
                for i in views[k] if i in frames
            })
            if cls_ids:
                if hasattr(det, "detect_person_masks_batch"):
                    masks = det.detect_person_masks_batch([frames[i] for i in cls_ids], batch_size=bs)
                    for i, m in zip(cls_ids, masks):
                        person[i] = m
                else:
                    for i in cls_ids:
                        f = frames[i]
                        m = np.zeros(f.shape[:2], bool)
                        for b in det.detect(f):
                            if b.label == "person" and b.mask is not None:
                                m |= b.mask
                        person[i] = m

        def render_one(k):
            p = pages[k]
            v = [i for i in views[k] if i in frames]
            if not v:
                return None
            if p.get("mode") == "ppt":
                f = frames[v[0]]
                H, W = f.shape[:2]
                x0, y0, x1, y1 = [int(round(t * scale)) for t in p["rect"]]
                x0, x1 = max(0, x0), min(W, x1)
                y0, y1 = max(0, y0), min(H, y1)
                im = f[y0:y1, x0:x1].copy()
                if p.get("pip_box"):
                    im = erase_pip_region(im, p["pip_box"], crop_origin=(x0, y0))
                valid = np.ones(im.shape[:2], np.uint8)
            else:
                im, valid = render_page(p, v, frames, cal, person, sc)

            s_mask = (p.get("grid") if p.get("cause") == "slide" and p.get("grid") is not None
                      else strokes(im, valid))
            return p, v, s_mask, float(valid.mean()), int(im.shape[1]), _encode_png_fast(im)

        # 只并行只读的合成和编码，按原页序收集结果，避免改变后续去重的先后关系。
        with (ThreadPoolExecutor(max_workers=2) if parallel else nullcontext()) as pool:
            results = pool.map(render_one, chunk_idxs) if pool else map(render_one, chunk_idxs)
            for result in results:
                processed += 1
                if result is not None:
                    p, v, s_mask, seen, width, png = result
                    ok_pages.append(p)
                    ok_views.append(v)
                    S.append(s_mask)
                    seen_list.append(seen)
                    img_widths.append(width)
                    png_bufs.append(png)
                if progress:
                    progress(processed, len(pages))
        del frames, person
        if not parallel:
            gc.collect()

    pages, views = ok_pages, ok_views
    kept = dedup(pages, [], [], precomputed=(S, seen_list, img_widths))
    del S, seen_list, img_widths
    if os.environ.get("BOARDSCAN_DEBUG"):           # 去重前的全部页，调去重用
        (out / "raw").mkdir(exist_ok=True)
        for k, buf in enumerate(png_bufs):
            (out / "raw" / f"p{k:03d}.png").write_bytes(buf)
        (out / "raw" / "pages.json").write_text(json.dumps(
            [{"k": k, "roi": p["roi"], "band": p["band"], "t0": p["t0"], "t1": p["t1"],
              "cause": p["cause"], "cells": p["cells"], "dup_of": p.get("dup_of"),
              "lost": p.get("dup_lost"), "kept": k in kept, "image": f"p{k:03d}.png"}
             for k, p in enumerate(pages)], indent=1), encoding="utf-8")
    print(f"[分页] {len(pages)} 页 → 去重后 {len(kept)} 页", flush=True)
    rows, kept_bufs, count = [], [], {}
    for k in kept:
        p, v = pages[k], views[k]
        key = (p["roi"], p["band"])
        n = count.get(key, 0)
        count[key] = n + 1
        stem = f"b{p['roi']:02d}e{p['band']:02d}_s{n:02d}"
        kept_bufs.append(png_bufs[k])
        rows.append({"stem": stem, "image": f"boards/{stem}.png", "board_id": p["roi"],
                     "mode": p.get("mode"), "t_start": p["t0"], "t_done": p["t1"],
                     "time_spans": p.get("time_spans") or [[round(float(p["t0"]), 3), round(float(p["t1"]), 3)]],
                     "t_picked": float(sc["t"][v[0]]),
                     "cause": p["cause"], "cells": p["cells"], "views": len(v),
                     "rect": p["rect"], "keep": True})
    del png_bufs
    gc.collect()

    do_filter = (os.environ.get("FILTER_SCREEN_BOARDS", "1") != "0") if filter_screen is None else bool(filter_screen)
    if do_filter and rows:
        fsb = _load_screen_filter()
        if fsb is not None:
            cls_model = None
            cls_path = _find_screen_cls_model(screen_cls_model)
            if cls_path is not None:
                try:
                    from ultralytics import YOLO  # noqa: PLC0415
                    cls_model = YOLO(str(cls_path))
                except Exception as exc:  # noqa: BLE001
                    print(f"[幕布过滤] 加载二分类权重失败，回退绿板启发式: {exc}", flush=True)
            kept_imgs = [_decode_png(b) for b in kept_bufs]
            keep_idx, dropped = fsb.filter_rendered_boards(rows, kept_imgs, cls_model=cls_model)
            del kept_imgs
            if dropped:
                print(f"[幕布过滤] 剔除 {len(dropped)} 页 → {dropped}", flush=True)
            rows = [rows[i] for i in keep_idx]
            kept_bufs = [kept_bufs[i] for i in keep_idx]

    return rows, kept_bufs


def _short_slide_ink(img):
    gray = cv2.cvtColor(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ink = gray < 150
    ink[335:] = False  # ignore slide footers
    return ink


def _short_slide(previous, early, late, *, exit_to_editor=False):
    """Require stable, sparse new text on paper, never a fade, repeat or blank."""
    if not previous.shape == early.shape == late.shape:
        return False
    a, b = _short_slide_ink(early), _short_slide_ink(late)
    size = int(b.sum())
    if not 150 <= size <= .035*b.size or (a ^ b).sum() > .12*size:
        return False
    old = _short_slide_ink(previous)
    if exit_to_editor:
        if old.sum()<150 or (b & ~old).sum()<.70*size or (old & ~b).sum()<.65*old.sum():
            return False
    elif old.sum() < 2*size or (b & ~old).sum() < .55*size:
        return False
    # Two separated rows of glyphs, including at least one away from the header.
    active = np.flatnonzero(b.sum(axis=1) >= 5)
    groups = np.split(active, np.where(np.diff(active) > 5)[0]+1)
    return sum(len(g) >= 5 for g in groups) >= 2 and active[-1] >= 65


def _before_editor(video, cal, sc, rows, buffers):
    """Catch a brief last exercise when a sidebar presentation exits to a bright desktop."""
    gray, times = sc.get("gray"), sc.get("t")
    if gray is None or times is None or len(times)<3:
        return []
    extra = []
    height, width = gray.shape[1:]
    for row, buf in zip(rows, buffers):
        if row.get("mode")!="ppt" or row.get("cause")!="slide" or not row.get("rect"):
            continue
        x,y,r,b = row["rect"]
        if x or y or not .65*width <= r/GRID <= .82*width or b/GRID < .9*height:
            continue
        j = int(np.searchsorted(times,row["t_done"],side="right"))
        for k in range(max(j+1,1), min(len(times)-1,j+12)):
            if not (1.5 < times[k]-row["t_done"] <= 12 and .8 <= times[k]-times[k-1] <= 1.2):
                continue
            # A side panel must actually disappear, not merely change its camera view.
            side = gray[k-1:k+2, height//3:,r//GRID+2:]
            if (side[0].mean()>80 or min(side[1].mean(),side[2].mean())<155
                    or gray[k-1,:,:r//GRID].mean()<180):
                continue
            if any(other.get("mode")=="ppt" and row["t_done"] < other["t_picked"] <= times[k]
                   for other in rows):
                break
            t = float(times[k])-.52
            try:
                pair = read_frames(video,cal,np.array([t-.24,t]),[0,1])
                if len(pair)!=2:
                    break
                scale = pair[1].shape[1]/(width*GRID)
                early, late = (pair[i][:round(b*scale),:round(r*scale)] for i in (0,1))
                if _short_slide(_decode_png(buf),early,late,exit_to_editor=True):
                    data = dict(row,t_start=t-.24,t_picked=t,t_done=t,time_spans=[[t-.24,t]],
                                views=1,cells=int(_short_slide_ink(late).sum()))
                    extra.append((data,_encode_png_fast(late)))
            except (cv2.error,OSError):
                pass
            break
    return extra


def _before_blackout(video, cal, sc, rows, buffers):
    """The fps filter samples near mid-second. Probe the native clock before a cut to black."""
    gray, times = sc.get("gray"), sc.get("t")
    if gray is None or times is None or len(times) < 3:
        return rows, buffers
    extra = _before_editor(video, cal, sc, rows, buffers)
    for row, buf in zip(rows, buffers):
        if row.get("mode") != "ppt" or row.get("cause") != "slide" or not row.get("rect"):
            continue
        j = int(np.searchsorted(times, row["t_done"], side="right"))
        if not 0 < j < len(times)-1 or not .8 <= times[j]-row["t_done"] <= 1.2:
            continue
        x,y,r,b = row["rect"]
        if r-x < gray.shape[2]*GRID*.5 or b-y < gray.shape[1]*GRID*.6:
            continue
        frames = gray[j-1:j+2, y//GRID:b//GRID, x//GRID:r//GRID]
        if frames[0].mean() < 185 or max(frames[1].mean(), frames[2].mean()) > 38:
            continue
        t = float(times[j])
        if any(other.get("mode") == "ppt" and abs(other["t_picked"]-t) < .5 for other in rows):
            continue
        try:
            pair = read_frames(video, cal, np.array([t-.16, t]), [0,1])
            if len(pair) != 2:
                continue
            scale = pair[1].shape[1] / (gray.shape[2]*GRID)
            left, top, right, bottom = [round(u*scale) for u in row["rect"]]
            early, late = (pair[i][top:bottom,left:right] for i in [0,1])
            if not _short_slide(_decode_png(buf), early, late):
                continue
            data = dict(row, t_start=t-.16,
                        t_picked=t, t_done=t, time_spans=[[t-.16,t]], views=1,
                        cells=int(_short_slide_ink(late).sum()))
            extra.append((data, _encode_png_fast(late)))
        except (cv2.error, OSError):
            continue
    if not extra:
        return rows, buffers
    merged = sorted(list(zip(rows, buffers))+extra, key=lambda pair: pair[0]["t_done"])
    # Preserve the bXXeYY_sZZ namespace consumed by OCR, figures and chapter references.
    counters = {}
    ordered = []
    for row, _ in merged:
        group = row["stem"].rsplit("_s", 1)[0]
        index = counters.get(group, 0)
        counters[group] = index+1
        stem = f"{group}_s{index:02d}"
        ordered.append(dict(row, stem=stem, image=f"boards/{stem}.png"))
    return ordered, [buf for _,buf in merged]


def _render_panels(video, sc, cal, pages):
    from mixed_capture import video_pages
    return [(row, _encode_png_fast(img)) for row, img in video_pages(video, sc, cal, pages)]


def deliver(
    video: str,
    cal: dict,
    sc: dict,
    out: Path,
    det=None,
    *,
    progress=None,
    filter_screen: bool | None = None,
    screen_cls_model: str | None = None,
) -> list[dict]:
    t0 = time.time()
    # 扫描结束后只有 CPU 预处理可以提前。此标志不宣布任何板图已可用。
    if preview_dir := os.getenv("L2T_CAPTURE_PREVIEW_DIR"):
        try:
            (Path(preview_dir) / "render.started").touch()
        except OSError:
            pass  # 启动优化不可用时仍可等正式清单
    mixed = os.getenv("MIXED_BOARD_CAPTURE", "1") != "0"
    # 仅在大内存六路解码配置上让同屏 CPU 处理与分页精修重叠。
    # 遇到第一张需要配对的增量时等待最终的主图，避免缓存整段全分辨率帧。
    w, h = cal["size"]
    overlap = (mixed and os.getenv("BOARDSCAN_PANEL_READERS") == "6"
               and os.getenv("BOARDSCAN_READERS") == "3" and 0 < w*h <= 1920*1080
               and _resolve_render_max_frames() >= 24 and sc.get("gray") is not None)
    with (ThreadPoolExecutor(max_workers=1) if overlap else nullcontext()) as pool:
        if overlap:
            ready = Future()
            pending = pool.submit(_render_panels, video, sc, cal, ready)
        try:
            rows, kept_bufs = _render_primary(video, cal, sc, out, det, progress,
                                              filter_screen, screen_cls_model)
            rows, kept_bufs = _before_blackout(video, cal, sc, rows, kept_bufs)
            if overlap:
                ready.set_result(rows)
        except BaseException:
            # 主图处理异常时释放等待配对的工作线程，避免关闭线程池时互相等待。
            if overlap:
                ready.cancel()
            raise

        if mixed:
            # 只提前提交本次主图快照，最终清单仍等待同屏结果。
            if rows and (preview := os.getenv("L2T_CAPTURE_PREVIEW_DIR")):
                from mixed_capture import layouts
                if sc.get("gray") is not None and layouts(sc["gray"]):
                    try:
                        _stage_preview(Path(preview), rows, kept_bufs)
                    except OSError as exc:
                        print(f"[同屏] 预识别暂不可用，按完整清单继续：{exc}", flush=True)
            panel_start = time.monotonic()
            extras = pending.result() if overlap else _render_panels(video, sc, cal, rows)
            label = "并行处理后等待" if overlap else "检查完成"
            print(f"[同屏] {label} {time.monotonic() - panel_start:.1f}s", flush=True)
    if mixed and extras:
        merged = sorted(list(zip(rows, kept_bufs)) + extras, key=lambda pair: pair[0]["t_done"])
        rows, kept_bufs = map(list, zip(*merged))
        print(f"[同屏] 新增 {len(extras)} 个板书局部或课件页面", flush=True)
    before = len(rows)
    rows, kept_bufs = distinct_slides(rows, kept_bufs)
    if len(rows) < before:
        print(f"[课件] 合并 {before - len(rows)} 份同帧同时段的重复截图", flush=True)
    (out / "boards").mkdir(exist_ok=True)
    for old in (out / "boards").glob("*.png"):
        old.unlink()
    for r, buf in zip(rows, kept_bufs):
        (out / r["image"]).write_bytes(buf)
    write_board_manifest(out, video, rows)
    print(f"[分页+精修] {time.time() - t0:.1f}s  {len(rows)} 页", flush=True)
    return rows


def _stage_preview(folder, rows, buffers):
    """仅工作流本次创建的私有临时目录。所有图写入后一次性提交清单。"""
    primary, images = distinct_slides(rows, buffers)
    (folder / "boards").mkdir()
    for r, buf in zip(primary, images, strict=True):
        (folder / r["image"]).write_bytes(buf)
    tmp = folder / "preview.tmp"
    tmp.write_text(json.dumps({"boards": primary}, ensure_ascii=False), "utf8")
    tmp.replace(folder / "boards.json")


def write_board_manifest(out: Path, video: str, rows: list[dict]) -> None:
    try:
        video_ref = Path(os.path.relpath(video, out)).as_posix()
    except ValueError:  # Windows 文件位于不同卷
        video_ref = str(Path(video).absolute())
    (out / "boards.json").write_text(json.dumps(
        {"video": video_ref, "boards": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

