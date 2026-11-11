"""板面定位（原型）：初始板面四边形 + 逐帧跟踪。

对应 01 新方案里的 (B) 阶段：
  · 初始：人工 `--roi` 优先；否则用 YOLOE 在抽稀帧上**逐像素投票**找出稳定的板面；
  · 之后：**模板匹配**逐帧跟踪（板平移是主要运动方式），返回新的四边形与置信度；
  · 相机不动这一点只用来省事（背景静止），**不能**用来假设板不动。

⚠️ 原型只做平移（+搜索窗），不做旋转/透视的完整单应估计。
   推拉黑板被推斜、或镜头有轻微旋转时，需要升级成特征点单应（见 README「已知限制」）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


# ────────────────────────────────────────────────────────────── 四边形工具
def rect_quad(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """轴对齐矩形 → 4×2 四边形（tl, tr, br, bl）。"""
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """四个点排成 tl, tr, br, bl（保证 warp 不翻转）。"""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s = p.sum(1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]],
                    np.float32)


def quad_bbox(q: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def _raster_window(quads, shape):
    """只在几个四边形的外接框（裁到画面内）里栅格化：结果与整幅画布逐像素相同，
    1080p 下每次少分配/扫描 ~2 MB（原来 quad_iou 占 ① 单帧 ~24 ms）。"""
    h, w = shape
    pts = [np.round(q).astype(np.int32) for q in quads]
    allp = np.concatenate(pts)
    x0, y0 = np.clip(allp.min(0), 0, [w, h])
    x1, y1 = np.clip(allp.max(0) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return None, pts
    off = np.array([x0, y0], np.int32)
    return (int(x0), int(y0), int(x1), int(y1)), [p - off for p in pts]


def quad_iou(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> float:
    """两个四边形的 IoU（栅格化求交，够用且不怕凹形）。"""
    win, (pa, pb) = _raster_window([a, b], shape)
    if win is None:
        return 0.0
    x0, y0, x1, y1 = win
    ma = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [pa], 1)
    cv2.fillPoly(mb, [pb], 1)
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    return inter / union if union else 0.0


def quad_area_frac(q: np.ndarray, shape: tuple[int, int]) -> float:
    h, w = shape
    win, (pq,) = _raster_window([q], shape)
    if win is None:
        return 0.0
    x0, y0, x1, y1 = win
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [pq], 1)
    return float(m.sum()) / (h * w)


# ────────────────────────────────────────────────────────────── 初始板面
def boards_from_roi_args(roi_args: list[str]) -> list[np.ndarray]:
    """`--roi x1,y1,x2,y2`（可重复）→ 四边形列表。"""
    out = []
    for s in roi_args:
        v = [float(x) for x in str(s).replace(" ", "").split(",")]
        if len(v) != 4:
            raise ValueError(f"--roi 需要 4 个数：{s!r}")
        out.append(rect_quad(*v))
    return out


def boards_from_yoloe(
    video: Path,
    *,
    t0: float = 0.0,
    t1: float | None = None,
    n_frames: int = 40,
    min_area_frac: float = 0.03,
    vote_frac: float = 0.35,
    method: str = "vote",
    weights: str | None = None,
    verbose: bool = True,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """在抽稀帧上跑 YOLOE，得到稳定的板面四边形。

    method:
      vote    （默认）逐像素投票的共识区 —— 天花板/时钟/墙从来不是板面，天然 0 票被排除；
              板被老师挡住的那几帧也不会把该区域从共识里抹掉（其它帧投了票）。
      cluster 逐帧四边形按 IoU 聚类后取外包 —— 板在画面里移动时更稳，代价是可能多圈背景。

    返回 (quads, board_vote, person_vote)；投票图留着画诊断。
    """
    from detect_board import BOARD_LABELS, BoardDetector
    from weights import find as find_weights

    det = BoardDetector(weights=find_weights(weights), verbose=False)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频：{video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"视频帧率无效，无法按时间定位：{video} (fps={fps})")
    # ⚠️ 只在本次要处理的区间里抽样：整片抽（比如 2 小时的课）时大部分时间画面里
    #    根本没有那块板，投票率上不去，会误判成"找不到板"。
    a = int(max(0.0, t0) * fps)
    b = min(max(int((t1 if t1 else total / fps) * fps), a + 1), max(total - 1, 1))
    idxs = np.unique(np.linspace(a, b, n_frames).astype(int))

    bvotes = pvotes = None
    used = 0
    per_frame: list[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        if bvotes is None:
            shape = frame.shape[:2]
            bvotes = np.zeros(shape, np.float32)
            pvotes = np.zeros(shape, np.float32)
        used += 1
        for bd in det.detect(frame):
            if bd.label in BOARD_LABELS:
                bvotes += bd.mask.astype(np.float32)
                poly = getattr(bd, "polygon", None)
                if poly is not None and len(poly) >= 3:
                    per_frame.append(order_quad(cv2.boxPoints(
                        cv2.minAreaRect(np.asarray(poly, np.float32)))))
            elif bd.label == "person":
                pvotes += bd.mask.astype(np.float32)
    cap.release()
    if bvotes is None or used == 0:
        raise RuntimeError("YOLOE 一帧都没读到")
    bvotes /= used
    pvotes /= used
    h, w = bvotes.shape

    quads: list[np.ndarray] = []
    if method == "cluster":
        clusters: list[list[np.ndarray]] = []
        for q in per_frame:
            for c in clusters:
                if quad_iou(q, c[0], (h, w)) >= 0.5:
                    c.append(q)
                    break
            else:
                clusters.append([q])
        for c in clusters:
            if len(c) < max(3, 0.15 * used):        # 出现太少的实例不算稳定板面
                continue
            ctr = np.mean([q.mean(0) for q in c], axis=0)
            corners = [c[int(np.argmax([float(np.linalg.norm(q[k] - ctr))
                                        for q in c]))][k] for k in range(4)]
            quads.append(order_quad(np.asarray(corners, np.float32)))
    else:
        stable = (bvotes >= vote_frac).astype(np.uint8)
        stable = cv2.morphologyEx(stable, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(stable, 8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < min_area_frac * h * w:
                continue
            m = (lab == k).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                quads.append(order_quad(cv2.boxPoints(
                    cv2.minAreaRect(max(cnts, key=cv2.contourArea)))))

    # 轻微外扩：检测框常贴边偏内，不外扩就会"漏切一条边"（实测踩过）。
    puffed = []
    for q in quads:
        ctr = q.mean(0)
        w0 = float(np.linalg.norm(q[1] - q[0]))
        d = np.asarray([np.linalg.norm(q[k] - ctr) for k in range(4)], np.float32)
        puffed.append(order_quad(
            ctr + (q - ctr) * (1.0 + 0.012 * w0 / np.maximum(d, 1e-6))[:, None]))
    quads = sorted(puffed, key=lambda q: -quad_area_frac(q, (h, w)))
    if verbose:
        print(f"[定位] YOLOE 抽了 {used} 帧（{method} 法）：逐帧实例 {len(per_frame)} 个 → "
              f"稳定板面 {len(quads)} 块（外扩 1.2%）")
    return quads, bvotes, pvotes


# ────────────────────────────────────────────────────────────── 逐帧定位
def load_detector(weights: str | None = None, device: str | None = None):
    """YOLOE 检测器（逐帧定板面用；板会滑动，所以不能只检测一次）。"""
    from detect_board import BoardDetector
    from weights import find as find_weights
    return BoardDetector(weights=find_weights(weights), device=device, verbose=False)


def detect_board_quads(frame, det, *, min_area_frac: float = 0.01,
                       dets=None) -> list[np.ndarray]:
    """一帧里所有「板面」实例的四边形，按面积从大到小。

    这是**每帧都要做**的事：板会滑动，位置不是常量。``dets`` 传入本帧已有的
    ``det.detect(frame)`` 结果时直接复用（人形掩码也要同一次检测）。
    """
    from detect_board import BOARD_LABELS
    out: list[tuple[float, np.ndarray]] = []
    h, w = frame.shape[:2]
    for b in (det.detect(frame) if dets is None else dets):
        if b.label not in BOARD_LABELS:
            continue
        poly = getattr(b, "polygon", None)
        if poly is None or len(poly) < 3:
            continue
        q = order_quad(cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, np.float32))))
        a = quad_area_frac(q, (h, w))
        if a >= min_area_frac:
            out.append((a, q))
    out.sort(key=lambda t: -t[0])
    return [q for _, q in out]


def associate(prev_quads: list[np.ndarray], new_quads: list[np.ndarray],
              shape: tuple[int, int], iou_min: float = 0.25) -> dict[int, np.ndarray]:
    """把本帧检出的板，按 IoU 最大匹配到上一帧的板（贪心）。

    返回 {上一帧的板序号: 本帧四边形}；没匹配上的板不在返回值里（由跟踪兜底）。
    """
    pairs = []
    for i, pq in enumerate(prev_quads):
        for j, nq in enumerate(new_quads):
            iou = quad_iou(pq, nq, shape)
            if iou >= iou_min:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_i, used_j, out = set(), set(), {}
    for iou, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out[i] = new_quads[j]
    return out


# ────────────────────────────────────────────────────────── 面板切分
def _bands(ratio, n: int, thr: float, min_frac: float) -> list[tuple[int, int]]:
    """在 0~1 的占比曲线上找「连续 ≥min_frac 且 占比 ≥thr」的条带。"""
    out, s = [], None
    for i, v in enumerate(ratio):
        if v >= thr and s is None:
            s = i
        elif v < thr and s is not None:
            if i - s >= min_frac * n:
                out.append((s, i))
            s = None
    if s is not None and n - s >= min_frac * n:
        out.append((s, n))
    return out


def _dedup(vals: list[float], gap: float) -> list[float]:
    """把挨得很近的候选并成一个。"""
    out: list[float] = []
    for v in sorted(vals):
        if not out or v - out[-1] > gap:
            out.append(v)
    return out


def _grow_for_ink(rects: list[tuple[int, int, int, int, int, int]],
                  ink: np.ndarray, shape: tuple[int, int], *,
                  band: int = 12, grow_frac: float = 0.02, passes: int = 3
                  ) -> list[tuple[int, int, int, int, int, int]]:
    """矩形边缘 band 像素内出现笔画 → 该边向外扩 grow 像素（防缝/削边切字）。

    动机：切缝两侧的 overlap（4~6px）和 trim_frame 的边界都按「几何/颜色」定，
    贴着缝或贴着书写区边缘写的粉笔字仍可能被切掉半个笔画。这里用**笔画掩码**
    复核：边缘带里真的有字就把边推出去——宁可多带一条缝，也不切字。
    迭代 passes 轮：一条长笔画跨过缝时，第一轮外扩后新边缘带里仍是同一根
    笔画，就继续推，直到把它整根包进来（每轮步长封顶 grow_frac×边长，防失控；
    ink 掩码里没有静止钢梁/板框，不会跟着缝框越长越远）。
    """
    h, w = shape
    grow_x = max(8, int(grow_frac * w))
    grow_y = max(8, int(grow_frac * h))
    out = list(rects)
    for _ in range(max(1, int(passes))):
        changed = False
        nxt: list[tuple[int, int, int, int, int, int]] = []
        for (r, c, x0, y0, x1, y1) in out:
            if x0 > 0 and bool(ink[y0:min(y1, y0 + band), x0:min(x1, x0 + band)].any()):
                x0 = max(0, x0 - grow_x)
                changed = True
            if x1 < w and bool(ink[y0:min(y1, y0 + band), max(x0, x1 - band):x1].any()):
                x1 = min(w, x1 + grow_x)
                changed = True
            if y0 > 0 and bool(ink[y0:min(y1, y0 + band), x0:x1].any()):
                y0 = max(0, y0 - grow_y)
                changed = True
            if y1 < h and bool(ink[max(y0, y1 - band):y1, x0:x1].any()):
                y1 = min(h, y1 + grow_y)
                changed = True
            nxt.append((r, c, x0, y0, x1, y1))
        out = nxt
        if not changed:
            break
    return out


def board_base(bgr: np.ndarray) -> np.ndarray:
    """"板面色"基准：取画面**中心区**的中值色（避开四边的金属框/墙面/粉笔槽）。"""
    h, w = bgr.shape[:2]
    c = bgr[int(h * 0.3):max(int(h * 0.7), int(h * 0.3) + 1),
            int(w * 0.3):max(int(w * 0.7), int(w * 0.3) + 1)]
    return np.median(c.reshape(-1, 3), axis=0).astype(np.float32)


def board_mask(bgr: np.ndarray, base: np.ndarray | None = None, *,
               dh: int = 18, ds: int = 70, dv: int = 70,
               sat_lo: int = 40) -> np.ndarray:
    """板面色掩码（HSV 容差版）。

    ⚠️ 别用 BGR 欧氏距离：板面有光照梯度（实测 `data/1010` 左半板 V≈64、
    右半板 V≈100），拿 BGR 距离卡一个 tol 会把"暗半边"整片判成非板面，
    循着它裁边能一路啃到书写区里（实测左边界被啃掉 223 px）。
    HSV 里色相同一、只是明度差，容差一给就分得开。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if base is None:
        base = board_base(bgr)
    b = cv2.cvtColor(np.uint8([[base]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.int16)
    H, S, V = (hsv[..., i].astype(np.int16) for i in range(3))
    dH = np.abs(H - b[0])
    dH = np.minimum(dH, 180 - dH)                       # 色相是环形的
    sat_ok = (S < sat_lo) if b[1] < sat_lo else (np.abs(S - b[1]) < ds)
    return (dH < dh) & sat_ok & (np.abs(V - b[2]) < dv)


def trim_frame(bgr: np.ndarray, *, max_side_frac: float = 0.15,
               min_area_frac: float = 0.70, run_frac: float = 0.01,
               base: np.ndarray | None = None,
               ink: np.ndarray | None = None,
               verbose: bool = False) -> tuple[int, int, int, int] | None:
    """削掉贴着**组件四边**的金属外框/钢梁/粉笔槽/幕布白条，返回书写区。

    动机（实测）：`data/1010` 上排右侧面板从没写过字，但它的画布顶上带着
    钢梁，钢梁的反光+悬着的笔在黑板上刷出 11.5% 的"墨迹" → 空板判据被顶穿，
    一块空板被当成成品落盘。钢梁自己的亮边还会被 `split_panels` 当成"横缝"
    （实测把组件切成"梁带 + 两块面板"）。

    做法：从四条边向内扫，找**第一条"板面色过半"的行/列**，它外面就是外框。
    只用一条判据（板面色），不叠加"框特征"：实测梁的下半段是被阴影压暗的，
    亮/暗特征都够不到 0.35，叠加它会让扫描停在梁中间（61 而不是 97）。
    两道自检保证只削外圈、不碰内容：
      · 每条边最多削 `max_side_frac`；
      · 削完面积不得低于原图的 `min_area_frac`。
    另外要求"连续 run_frac 比例的行/列都是板面色"才算撞到书写区，免得一行噪声
    就把扫描停住。
    """
    h, w = bgr.shape[:2]
    bm = board_mask(bgr, base)
    row_b, col_b = bm.mean(1), bm.mean(0)

    def first_solid(frac: np.ndarray, n: int) -> int:
        run = max(1, int(round(n * run_frac)))
        lim = n - run
        for k in range(lim + 1):
            if frac[k:k + run].min() >= 0.5:            # 连续 run 行/列都是书写面
                return k
        return n

    lim_y, lim_x = max(1, int(h * max_side_frac)), max(1, int(w * max_side_frac))
    top = min(first_solid(row_b, h), lim_y)
    bot = min(first_solid(row_b[::-1], h), lim_y)
    left = min(first_solid(col_b, w), lim_x)
    right = min(first_solid(col_b[::-1], w), lim_x)
    if top == bot == left == right == 0:
        return None
    box = (left, top, w - right, h - bot)
    if ink is not None:
        # 笔画复核（防切字）：边界内侧 band 里真有笔画 → 这一侧不削。
        # 宁可多带一条框，也不把贴着书写区边缘写的字切掉半个——
        # 光照梯度曾让"第一条板面色行"扫进书写区（BGR 时代啃掉 223px），这是保险丝。
        m = 6
        l, t2, r2, b2 = box
        if l > 0 and float(ink[t2:b2, l:l + m].mean()) >= 0.015:
            l = 0
            if verbose:
                print("[trim] 左缘内侧有笔画 → 左侧不削")
        if r2 < w and float(ink[t2:b2, r2 - m:r2].mean()) >= 0.015:
            r2 = w
            if verbose:
                print("[trim] 右缘内侧有笔画 → 右侧不削")
        if t2 > 0 and float(ink[t2:t2 + m, l:r2].mean()) >= 0.015:
            t2 = 0
            if verbose:
                print("[trim] 顶缘内侧有笔画 → 顶部不削")
        if b2 < h and float(ink[b2 - m:b2, l:r2].mean()) >= 0.015:
            b2 = h
            if verbose:
                print("[trim] 底缘内侧有笔画 → 底部不削")
        box = (l, t2, r2, b2)
    if (box[2] - box[0]) * (box[3] - box[1]) < min_area_frac * h * w:
        return None
    return box


def split_panels(bgr: np.ndarray, ink: np.ndarray | None = None, *,
                 panels: tuple[int, int] | None = None,
                 force: bool = False,
                 min_seam_frac: float = 0.003,
                 seam_thr: float = 0.60,
                 v_thr: float = 0.6,
                 zero_ink_thr: float = 0.01,
                 min_panel_frac: float = 0.06,
                 verbose: bool = False) -> list[tuple[int, int, int, int, int, int]]:
    """把一整块板面切成物理面板。

    参数
    ----
    bgr  : **板本地**的板面图（用中值板，别用单帧——单帧判据噪声大）
    ink  : 板本地的笔画掩码（可为 None）；用来做「零墨迹带」判据
    panels: 期望的面板布局 (行, 列)。
            ⚠️ **默认只在"真的检测到缝"的方向上切** —— 没找到缝就不切，
               因为按几何均分很可能从一块完整面板中间切开（实测踩过：
               `--panels 2x2` 把上排一整块面板竖着切成两半，字被切断）。
            `force=True` 才退化成"几何均分 + 吸附到最近的实测缝"。

    返回 [(row, col, x0, y0, x1, y1)]，坐标在 bgr 内（已含 overlap padding）。

    判据（方案里的三级证据）：
      横缝 —— 「亮(V>110) + 低饱和(S<70)」的整行占比 ≥0.6，且连续 ≥0.3% 高，
              **且两侧都必须是书写面**（板面色过半）；
              实测在 data/1010 的板面上命中，非常干净。
      纵缝 —— **分排**做（推拉面板上下排不共线），三信号投票，至少两个同意：
              ① 板面色不连续：该列"不是板面色"的占比 ≥85%
              ② 零墨迹：缝上不该有粉笔字
              ③ 两侧都有内容：真的面板分界，左右两边都应该写过字
    找不到缝就不切（宁可给整块，也不要把内容切坏）。
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(np.int16)
    S = hsv[..., 1].astype(np.int16)
    bm = board_mask(bgr)                            # 板面色掩码（HSV 容差，抗光照梯度）

    # ① 横缝候选：亮 + 低饱和（板框/钢梁/粉笔槽都是"亮且几乎无彩"）
    #    护栏：离上下边 6% 以内不算缝（那是外框）；**两侧都得是书写面**。
    #    ⚠️ 两侧判据以前是"两侧都有墨迹"，这是错的：钢梁的反光+阴影在严格笔画
    #       掩码上有 28%~32% 命中，于是"梁与板面之间"那条外框边会被当成真缝
    #       （实测把上排右侧组件切成"梁带 + 两块面板"，梁带还成了空板成品）。
    #       真实的缝分隔的是**两块书写面**，跟"此刻有没有写字"无关 —— 改成看板面色。
    #    ⚠️ 也**不再要求"缝上零墨迹"**：理由同上，真缝会被反光毙掉。
    seam_row = ((V > 110) & (S < 70)).mean(1)
    cand_y: list[float] = []
    for a2, b2 in _bands(seam_row, h, seam_thr, min_seam_frac):
        y = (a2 + b2) / 2.0
        if not (0.06 * h <= y <= 0.94 * h):
            continue
        yi = int(y)
        if (bm[:max(yi - 2, 1)].mean() < 0.5
                or bm[min(yi + 3, h - 1):].mean() < 0.5):
            continue                                # 一侧不是书写面 → 那是外框边，不是缝
        cand_y.append(float(y))
    hseams = _dedup(cand_y, gap=0.04 * h)

    # 行带：0 → 缝 → h（缝宽按 ±3% 高留白）
    row_edges = [0.0] + hseams + [float(h)]
    row_bands = []
    for a, b in zip(row_edges, row_edges[1:]):
        y0, y1 = int(a + (0.03 * h if a > 0 else 0)), int(b - (0.03 * h if b < h else 0))
        if y1 - y0 >= min_panel_frac * h:
            row_bands.append((y0, y1))

    # ② 纵缝：每条横带内单独找（推拉面板上下排不共线）。三道护栏，缺一不切：
    #    ① 连续：该列上「不是板面色」的像素要占整条带高 ≥85%（假缝过不了这条——
    #       它往往只出现在角落/被老师挡的一小段）
    #    ② 零墨迹：缝上不该有粉笔字
    #    ③ 两侧都有内容：真的面板分界，左右两边都应该写过字；否则那是板面空白边缘
    rows: list[tuple[int, int, list[float]]] = []
    vseam_cand: dict[int, list[float]] = {}
    for k, (y0, y1) in enumerate(row_bands):
        band = slice(y0, y1)
        notboard = 1.0 - bm[band].mean(0)             # 每列"不是板面色"的占比
        edge = np.abs(cv2.Sobel(cv2.cvtColor(bgr[band], cv2.COLOR_BGR2GRAY),
                                cv2.CV_32F, 1, 0, ksize=3)).mean(0)
        edge = edge / max(float(edge.max()), 1e-6)
        ink_col = (ink[band].mean(0) if ink is not None
                   else np.zeros(w, np.float32))
        vseams: list[float] = []
        x = int(0.08 * w)                              # 离边 8% 以内不当缝
        while x < int(0.92 * w):
            if (notboard[x] >= 0.85 and ink_col[x] <= zero_ink_thr
                    and edge[x] >= 0.35):
                a = x
                while x < w and notboard[x] >= 0.85:
                    x += 1
                b = x
                if (b - a) <= 0.02 * w:                # 缝要窄
                    left, right = ink[band][:, :a], ink[band][:, b:]
                    if (left.size and right.size and left.mean() >= 0.01
                            and right.mean() >= 0.01):
                        vseams.append((a + b) / 2.0)
                continue
            x += 1
        vseams = [v for i, v in enumerate(sorted(vseams))
                  if i == 0 or v - sorted(vseams)[i - 1] >= 0.10 * w]
        vseam_cand[k] = vseams
        rows.append((y0, y1, vseams))

    # ③ 期望布局：**有缝才切**；force 才允许几何均分兜底。
    #    给定期望行列时，从候选缝里挑**最靠近均分位置**的（±18% 内），
    #    而不是要求"缝数正好等于期望数"——真缝位置几乎不会正好在均分线上。
    if panels:
        pr, pc = panels
        if pr > 1 and len(hseams) != pr - 1:
            grid = [h * (i + 1) / pr for i in range(pr - 1)]
            picked = []
            for g in grid:
                near = [y for y in hseams if abs(y - g) <= 0.18 * h]
                picked.append(min(near, key=lambda y: abs(y - g)) if near else None)
            if all(p is not None for p in picked) and len(set(picked)) == pr - 1:
                hseams = sorted(picked)
                if verbose:
                    print(f"[面板] 按期望 {pr} 行选中横缝 "
                          f"{[round(y / h, 3) for y in hseams]}")
            else:
                if verbose:
                    print(f"[面板] 期望 {pr} 行，但候选横缝 "
                          f"{[round(y / h, 3) for y in hseams]} 对不上 → 不强行分行")
                hseams = []
        if force and pr > 1 and not hseams:
            hseams = [h * (i + 1) / pr for i in range(pr - 1)]
        # 用选定的横缝重建行带。⚠️ 旧版在这里把每条带向缝内缩 3%h（771px 里
        # ±23px），结果横缝上下出现两块面板**都不覆盖**的死区，跨缝书写的
        # 一行字必然被拦腰切断（20min 测试 b00p00_s00 实测）。现改为与列方向
        # 一致的「外扩重叠」：缝两侧各向外 pad_r，两带重叠 2×pad_r——
        # 贴缝的字至少落在一块面板里，缝上的钢梁最多在两块面板里各出现一次。
        pad_r = max(4, int(0.004 * h))
        row_edges = [0.0] + list(hseams) + [float(h)]
        row_bands = []
        for a3, b3 in zip(row_edges, row_edges[1:]):
            y0 = max(0, int(a3) - (pad_r if a3 > 0 else 0))
            y1 = min(h, int(b3) + (pad_r if b3 < h else 0))
            if y1 - y0 >= min_panel_frac * h:
                row_bands.append((y0, y1))
        rows = [(y0, y1, []) for y0, y1 in row_bands]
        for k, (y0, y1, vs) in enumerate(rows):
            band_v = [v for v in vs]
            if pc > 1 and len(band_v) != pc - 1:
                grid = [w * (i + 1) / pc for i in range(pc - 1)]
                picked = []
                for g in grid:
                    near = [v for v in vseam_cand.get(k, []) if abs(v - g) <= 0.18 * w]
                    picked.append(min(near, key=lambda v: abs(v - g)) if near else None)
                if all(p is not None for p in picked) and len(set(picked)) == pc - 1:
                    band_v = sorted(picked)
                elif force:
                    band_v = grid
                else:
                    band_v = []                     # 找不到真缝 → 这一排不切
            rows[k] = (y0, y1, band_v)

    # ④ 组装面板矩形（缝两侧各留 overlap，避免切掉贴着缝写的字）
    pad = max(4, int(0.004 * w))
    out: list[tuple[int, int, int, int, int, int]] = []
    top = 0.0
    for r, (y0, y1, vs) in enumerate(rows):
        xs = [0.0] + list(vs) + [float(w)]
        for c, (a, b) in enumerate(zip(xs, xs[1:])):
            x0 = max(0, int(a) - (pad if a > 0 else 0))
            x1 = min(w, int(b) + (pad if b < w else 0))
            if (x1 - x0) < min_panel_frac * w or (y1 - y0) < min_panel_frac * h:
                continue
            out.append((r, c, x0, y0, x1, y1))
    if ink is not None and out:
        out = _grow_for_ink(out, ink, (h, w))
    if verbose:
        print(f"[面板] 横缝 {[round(y / h, 3) for y in hseams]}；"
              f"每排纵缝 {[[round(v / w, 3) for v in vs] for _, _, vs in rows]}；"
              f"→ {len(out)} 块面板（已按笔画复核外扩贴边矩形）")
    return out


# ────────────────────────────────────────────────────────────── 逐帧跟踪
class Tracker:
    """单块板的平移跟踪：上一帧板面小图 → 本帧搜索窗内找最大 NCC。

    置信度低于阈值时**不更新位置**（宁可原地不动，也不要跟着背景乱跳）——
    对应方案里「跟踪失败保持上次位置 + 该帧不参与投票」。
    """

    def __init__(self, quad: np.ndarray, *, down: float = 0.5,
                 search: float = 0.3, min_conf: float = 0.35) -> None:
        self.quad = order_quad(quad)
        self.down = down                 # 工作缩放（0.25 = 1/4，够快）
        self.search = search             # 搜索窗 = 板尺寸的 35%
        self.min_conf = min_conf
        self.conf = 1.0
        self.lost_streak = 0

    def _patch(self, gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        x0, y0, x1, y1 = quad_bbox(self.quad)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
        return gray[y0:y1, x0:x1].copy(), (x0, y0)

    def update(self, prev_gray: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, float]:
        tpl, (ox, oy) = self._patch(prev_gray)
        if tpl.size == 0 or tpl.shape[0] < 8 or tpl.shape[1] < 8:
            return self.quad, 0.0
        s = self.down
        tpl_s = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = quad_bbox(self.quad)
        mx, my = int((x1 - x0) * self.search), int((y1 - y0) * self.search)
        sx0, sy0 = max(x0 - mx, 0), max(y0 - my, 0)
        sx1, sy1 = min(x1 + mx, gray.shape[1]), min(y1 + my, gray.shape[0])
        win = gray[sy0:sy1, sx0:sx1]
        if win.shape[0] < tpl_s.shape[0] or win.shape[1] < tpl_s.shape[1]:
            return self.quad, 0.0
        win_s = cv2.resize(win, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(win_s, tpl_s, cv2.TM_CCOEFF_NORMED)
        _, conf, _, loc = cv2.minMaxLoc(res)
        if conf < self.min_conf:
            self.conf = float(conf)
            self.lost_streak += 1
            return self.quad, float(conf)
        # 亚像素细化：整数峰附近做相位相关。少了这一步，跨帧中值会把细笔画糊开
        # （中值板比单帧糊的根因就在这里）。
        sub_x = sub_y = 0.0
        rx, ry = int(round(loc[0])), int(round(loc[1]))
        sub = win_s[ry:ry + tpl_s.shape[0], rx:rx + tpl_s.shape[1]]
        if sub.shape == tpl_s.shape:
            (sdx, sdy), resp = cv2.phaseCorrelate(np.float32(tpl_s), np.float32(sub))
            if resp > 0.05 and abs(sdx) < 3 and abs(sdy) < 3:
                sub_x, sub_y = float(sdx), float(sdy)
        dx = (sx0 + (loc[0] + sub_x) / s) - ox
        dy = (sy0 + (loc[1] + sub_y) / s) - oy
        self.quad = order_quad(self.quad + np.array([dx, dy], np.float32))
        self.conf = float(conf)
        self.lost_streak = 0
        return self.quad, float(conf)


# ────────────────────────────────────────────────────────────── 板本地坐标
def board_homography(quad: np.ndarray, canvas: tuple[int, int]) -> np.ndarray:
    """板四边形 → 规范画布（板本地坐标系）。canvas = (w, h)。"""
    w, h = canvas
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(order_quad(quad), dst)


def canvas_for(quad: np.ndarray, width: int) -> tuple[int, int]:
    """按板的实际长宽比选画布尺寸（宽度固定，高度按比例）。"""
    q = order_quad(quad)
    bw = float(np.linalg.norm(q[1] - q[0]))
    bh = float(np.linalg.norm(q[3] - q[0]))
    return int(width), max(8, int(round(width * bh / max(bw, 1e-6))))


def warp_to_local(frame: np.ndarray, H: np.ndarray,
                  canvas: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(frame, H, canvas, flags=cv2.INTER_LINEAR)


def visible_local_mask(quads: list[np.ndarray], self_i: int,
                       canvas: tuple[int, int], person: np.ndarray | None,
                       person_H: np.ndarray | None) -> np.ndarray:
    """板本地可见掩码 = 板面 − 其它板 − 人（方案 §1 的可见掩码公式）。"""
    w, h = canvas
    vis = np.zeros((h, w), np.uint8)
    Hs = [board_homography(q, canvas) for q in quads]
    cv2.fillPoly(vis, [np.round(cv2.perspectiveTransform(
        order_quad(quads[self_i]).reshape(1, -1, 2), Hs[self_i])[0]).astype(np.int32)], 1)
    for j, q in enumerate(quads):
        if j == self_i:
            continue
        poly = cv2.perspectiveTransform(order_quad(q).reshape(1, -1, 2), Hs[self_i])[0]
        cv2.fillPoly(vis, [np.round(poly).astype(np.int32)], 0)
    if person is not None and person_H is not None and person.any():
        p = cv2.warpPerspective(person.astype(np.uint8), person_H, canvas,
                                flags=cv2.INTER_NEAREST)
        vis[p > 0] = 0
    return vis.astype(bool)
