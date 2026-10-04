"""
m3_boards.py —— 阶段 ①~③ 的实践代码：板面定位 / 分板 / 透视矫正 / 每板选帧

对应《方案与待办》里"建议推进顺序"的**第 1 步（A2 + A3）**，并顺带做了第 ④ 步（每板选帧）。
先解决最要命的问题：**当前板面外接框偏小、分板不准，导致漏掉板的下半部分内容。**

本脚本做什么：
  1. 抽帧（跳过黑帧/纯色帧）→ ECC 对齐到"最清晰的一帧"
  2. 时序中值 → 无老师的板面底板；同时记录**每个像素最早出现的帧号**（后续算书写顺序用）
  3. YOLOE 在全部采样帧上推理 → 黑板掩码并集（填洞）+ 逐帧人掩码
  4. 黑板掩码 → 连通域 → 每块板取**凸包的最小外接四边形**（不是外接矩形！）
  5. 每块板透视矫正到规范矩形 → 得到"板本地坐标系"
  6. 每块板独立选帧：清晰度 × (1 − 遮挡比例) 打分，取最佳帧
  7. **合成干净板面图**：用最佳帧的像素，但被人挡住的区域用中值底板补上
  8. 落盘：board_XX_clean.png / board_XX_median.png / board_XX.json + 总览图 + 报告

本脚本**不做什么**（留给下一步）：
  - 不划分"板面稳定段"（A1）——现在假定整段视频里板面不动
  - 不做 DBNet 文本检测与去重（第 ⑤~⑨ 步）

用法：
  python m3_boards.py test1.mp4 --frames 24 --outdir m3_out
  python m3_boards.py test1.mp4 --expect-panels 4 --work-width 1280
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def is_degenerate(frame: np.ndarray, min_mean: float = 8.0, min_std: float = 3.0) -> bool:
    """全黑 / 纯色 / 几乎没有内容的废帧（视频开头淡入黑帧很常见）。"""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(g.mean()) < min_mean or float(g.std()) < min_std


def to_work(frame: np.ndarray, work_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > work_width:
        frame = cv2.resize(frame, (work_width, int(round(h * work_width / w))), interpolation=cv2.INTER_AREA)
    return frame


def ecc_align(ref_gray: np.ndarray, gray: np.ndarray, motion: str = "euclidean", iters: int = 200):
    motion_map = {"translation": cv2.MOTION_TRANSLATION,
                  "euclidean": cv2.MOTION_EUCLIDEAN,
                  "affine": cv2.MOTION_AFFINE}
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        _, warp = cv2.findTransformECC(ref_gray, gray, warp, motion_map[motion], criteria, None, 5)
    except cv2.error:
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(gray))
        warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return warp


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 1)
    return ((m | (ff == 0).astype(np.uint8)) > 0)


def order_quad(pts: np.ndarray) -> np.ndarray:
    """四点排成 左上/右上/右下/左下。"""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def quad_area(q: np.ndarray) -> float:
    return float(abs(cv2.contourArea(q.reshape(-1, 1, 2).astype(np.float32))))


# --------------------------------------------------------------------------- #
# ① 抽帧 + 对齐 + 中值 + 最早出现帧号
# --------------------------------------------------------------------------- #
def load_frames(video: Path, n_frames: int, work_width: int, t0: float, t1: float,
                frame_interval: float = 4.0, frames_min: int = 24, frames_max: int = 240):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频 {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = total / fps if fps > 0 else 0.0
    t1 = dur if t1 <= 0 else min(t1, dur)
    span = max(0.0, t1 - max(0.0, t0))

    # 【抽帧数按视频长度自适应】
    # 固定 24 帧的问题不是"不够稳"，而是**直接限制书写顺序的精度**：
    # t_first 只能取采样时刻，24 帧跑 4.46 分钟的片子 = 采样间隔 11.6 秒，
    # 实测 19 行字的 t_first 只落进 3 个值（0.0 / 11.63 / 34.9），
    # 桶内的先后完全靠 y/x 兜底 —— 等于书写顺序这个功能没生效。
    # 现在按"目标采样间隔"反推帧数，再用上下限夹住（下限保证中值去老师有效，
    # 上限保证耗时与内存可控）。
    auto = n_frames <= 0
    if auto:
        n_frames = int(round(span / max(0.1, frame_interval))) if span > 0 else frames_min
        n_frames = max(frames_min, min(frames_max, n_frames))
    times = np.linspace(max(0.0, t0), t1, max(2, n_frames))
    if auto:
        real_iv = span / max(1, n_frames - 1)
        print(f"     抽帧数自动 = {n_frames}（时长 {span:.1f}s ÷ 目标 {frame_interval}s，"
              f"夹在 [{frames_min}, {frames_max}]）→ 实际间隔 {real_iv:.2f}s")
        if real_iv > 3 * frame_interval:
            print(f"     ⚠ 实际间隔远大于目标：受 --frames-max {frames_max} 限制。"
                  f"长视频若需要更细的书写顺序，请提高 --frames-max")

    frames, kept_times, skipped = [], [], 0
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        tries = 0
        while ok and fr is not None and is_degenerate(fr) and tries < 8:
            ok, fr = cap.read()
            tries += 1
            skipped += 1
        if not ok or fr is None or is_degenerate(fr):
            continue
        frames.append(to_work(fr, work_width))
        kept_times.append(float(t))
    cap.release()
    meta = dict(fps=fps, total=total, native=(w0, h0), duration=dur, skipped=skipped,
                n_sampled=len(frames), n_requested=n_frames, auto=auto,
                frame_interval=frame_interval)
    return frames, kept_times, meta


def build_median_and_firstseen(frames: list[np.ndarray], motion: str,
                               chunk: int = 24, mad_per_frame: int = 20000, seed: int = 0,
                               first_ref: str = "first", first_persist: int = 2):
    """对齐 → 中值 → 每像素"最早出现帧号"。

    内存注意：原实现直接 `np.stack(aligned).astype(np.float32)`，N=240 时要 2.7GB，
    再加一份 int16 的 diffs 就是 4GB —— 帧数一上调就会 OOM。
    现在中值**分块**求（块内精确中值，再对块中值取中值），MAD 用**像素抽样**估计，
    两者都不再需要常驻的整份 stack。
    """
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    sharp = [float(cv2.Laplacian(g, cv2.CV_64F).var()) for g in grays]
    ref_idx = int(np.argmax(sharp))
    ref = grays[ref_idx]
    h, w = ref.shape
    n = len(frames)

    aligned_c = []
    for c, g in zip(frames, grays):
        wp = ecc_align(ref, g, motion)
        aligned_c.append(cv2.warpAffine(c, wp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE))

    # ---- 分块求中值（去老师：走动/遮挡在时间上是少数派，被中值投掉）----
    step = max(1, min(int(chunk), n))
    parts = []
    for s in range(0, n, step):
        blk = np.stack(aligned_c[s:s + step], axis=0)
        parts.append(np.median(blk.astype(np.float32), axis=0))
        del blk
    median_bgr = (parts[0] if len(parts) == 1
                  else np.median(np.stack(parts, axis=0), axis=0)).astype(np.uint8)
    del parts
    median_gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY)

    # ---- MAD 稳健阈值：只抽样像素，避免为它再存一整份 (N,h,w) ----
    rng = np.random.default_rng(seed)
    k = int(min(mad_per_frame, h * w))
    sy = rng.integers(0, h, k)
    sx = rng.integers(0, w, k)
    med_i = median_bgr.astype(np.int16)
    samp = np.empty(n * k, np.int16)
    for i, ac in enumerate(aligned_c):
        samp[i * k:(i + 1) * k] = np.abs(ac.astype(np.int16) - med_i).max(axis=2)[sy, sx]
    samp = samp.astype(np.float32)
    mad = float(np.median(np.abs(samp - np.median(samp))))
    sigma = mad * 1.4826 + 1e-6
    thr = max(10.0, 3.0 * sigma)
    del samp

    first_seen = np.full((h, w), n, np.int32)

    # 【first_seen 必须拿"最早的状态"当参考，不能拿中值当参考】
    # 中值 = 出现时间超过一半的那个状态 = **终局板面**。用它当参考时，
    # "某像素第一次与中值不同"对剪辑前半段写下的内容就等于**第 0 帧**
    # （那些像素的中值本身就是墨迹，反倒是"还没写字"的那些帧与中值不同）。
    # 实测 67 帧那次：66.2% 的像素 first_seen=0、16.4% = n，
    # 于是 22 行字的 t_first 只落进 3 个值 —— 书写顺序等于没生效，
    # 而且**加密采样救不回来**（24 帧和 67 帧的结果一样都是 3 个值）。
    # 改用第 0 帧（对齐后）当参考：像素的 first_seen = "它第一次被改动"的帧号，
    # 这正是"老师什么时候写的"。
    # 再要求连续 persist 帧都不同，滤掉手快速扫过、反光闪烁这类单帧噪声。
    if first_ref == "median":
        base = median_bgr
    else:
        base = aligned_c[0]
    base_i = base.astype(np.int16)
    run = np.zeros((h, w), np.int16)
    persist = max(1, int(first_persist))
    for i in range(n):
        g = aligned_c[i].astype(np.int16)
        run = np.where(np.abs(g - base_i).max(axis=2) > thr, run + 1, 0).astype(np.int16)
        newly = (run >= persist) & (first_seen == n)
        first_seen[newly] = i - persist + 1
        del g

    info = dict(ref_idx=ref_idx, sharp_ref=sharp[ref_idx], thr=thr, sigma=sigma, n=n,
                median_chunk=step, mad_per_frame=k, first_ref=first_ref, persist=persist)
    return aligned_c, median_bgr, first_seen, info


# --------------------------------------------------------------------------- #
# ③ 板面定位
# --------------------------------------------------------------------------- #
def yolo_masks(frames: list[np.ndarray], weights: str, classes: list[str], conf: float):
    """逐帧推理，返回 (黑板掩码并集, 每帧人掩码)。"""
    from ultralytics import YOLOE
    model = YOLOE(weights)
    model.set_classes(classes)
    h, w = frames[0].shape[:2]
    board = np.zeros((h, w), bool)
    person_per_frame: list[np.ndarray] = []
    n_board = n_person = 0
    for fr in frames:
        person = np.zeros((h, w), bool)
        try:
            res = model.predict(fr, conf=conf, verbose=False)[0]
        except Exception:                                          # noqa: BLE001
            person_per_frame.append(person)
            continue
        if res.masks is not None:
            masks = res.masks.data.cpu().numpy()
            for k, cl in enumerate(res.boxes.cls):
                name = res.names[int(cl)]
                if name not in ("blackboard", "person") or k >= len(masks):
                    continue
                mk = masks[k]
                if mk.shape != (h, w):
                    mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                if name == "blackboard":
                    board |= mk > 0.5
                    n_board += 1
                else:
                    person |= mk > 0.5
                    n_person += 1
        person_per_frame.append(person)
    return board, person_per_frame, dict(n_board=n_board, n_person=n_person, frames=len(frames))


def locate_boards(board_mask: np.ndarray, expect: int, min_area_ratio: float):
    """黑板掩码 → 每块板的四边形（凸包最小外接矩形）。"""
    h, w = board_mask.shape
    m = (board_mask.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = fill_holes(m).astype(np.uint8) * 255

    def components(mm):
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(mm, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, bw, bh, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                                  int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                                  int(stats[i, cv2.CC_STAT_AREA]))
            if area >= min_area_ratio * h * w:
                out.append((x, y, bw, bh))
        return out

    comps = components(m)
    # 连通域太少（相邻板被连成一片）→ 逐步腐蚀，逼出板间暗缝
    erode_iter = 0
    while len(comps) < expect and erode_iter < 6:
        erode_iter += 1
        comps_try = components(cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode_iter))
        if len(comps_try) > len(comps):
            comps = comps_try
    # 太多（把一块板拆碎）→ 合并水平相邻且高度接近的
    if len(comps) > expect:
        comps.sort(key=lambda b: b[0])
        merged = [list(comps[0])]
        for b in comps[1:]:
            last = merged[-1]
            gap = b[0] - (last[0] + last[2])
            sim_h = max(last[3], b[3]) <= 1.5 * max(1, min(last[3], b[3]))
            if gap < 0.15 * h and sim_h:
                right = max(last[0] + last[2], b[0] + b[2])
                last[2] = right - last[0]
                last[3] = max(last[3], b[3])
                last[1] = min(last[1], b[1])
            else:
                merged.append(list(b))
        comps = [tuple(x) for x in merged]

    quads = []
    for (x, y, bw, bh) in comps:
        sub = np.zeros((h, w), np.uint8)
        sub[y:y + bh, x:x + bw] = m[y:y + bh, x:x + bw]
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        quad = order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))
        if quad_area(quad) >= min_area_ratio * h * w:
            quads.append(quad)
    quads.sort(key=lambda q: float(q[:, 0].mean()))
    return quads, dict(components=len(comps), erode_iter=erode_iter)


def expand_quad(quad: np.ndarray, ratio: float) -> np.ndarray:
    """把板四边形以质心为中心向外扩张 ratio 倍，用于给板边缘留出安全边。

    为什么要做：板四边形来自 YOLOE 黑板掩码的外接矩形，边线是**贴着**板面裁的。
    紧贴板顶的那一行字会被 y=0 切断（实测 line_0001 就是"板的上边框 + 首行字的上半截"，
    高 32px、宽高比 15.3，三个识别器分别读成 H3870 / Me / No.15，全是瞎猜）。
    外扩后首行重新完整；扩张量只有 2~3%，不会把邻板或板外大片背景带进来。
    """
    if ratio <= 0:
        return quad
    c = quad.mean(axis=0, keepdims=True)
    return (c + (quad - c) * (1.0 + ratio)).astype(np.float32)


def rectify(quad: np.ndarray, long_side: int = 1600, max_upscale: float = 2.0):
    """由板四边形算出规范矩形尺寸与变换矩阵。"""
    tl, tr, br, bl = quad
    W0 = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    H0 = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    scale = min(max_upscale, long_side / max(1.0, max(W0, H0)))
    W, H = max(64, int(round(W0 * scale))), max(64, int(round(H0 * scale)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    return cv2.getPerspectiveTransform(quad, dst), (W, H)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="板面定位 / 分板 / 透视矫正 / 每板选帧")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--frames", type=int, default=0,
                    help="抽帧数量；0=按视频长度自动（默认，推荐）")
    ap.add_argument("--frame-interval", type=float, default=4.0,
                    help="自动模式的目标采样间隔（秒）。越小→书写顺序越精细，但越慢越吃内存")
    ap.add_argument("--frames-min", type=int, default=24,
                    help="自动模式的帧数下限（中值去老师需要足够多帧）")
    ap.add_argument("--frames-max", type=int, default=240,
                    help="自动模式的帧数上限（控耗时与内存；长视频需要更细顺序就调大）")
    ap.add_argument("--first-seen-ref", default="first", choices=["first", "median"],
                    help="书写顺序参考帧：first=第0帧(默认,正确)；median=中值(旧行为,已证实失效)")
    ap.add_argument("--first-seen-persist", type=int, default=2,
                    help="连续几帧都变化才算'开始写'，滤掉手扫过/反光这类单帧噪声")
    ap.add_argument("--work-width", type=int, default=1280, help="工作分辨率宽度")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0, help="0 表示到片尾")
    ap.add_argument("--motion", default="euclidean", choices=["translation", "euclidean", "affine"])
    ap.add_argument("--yolo-weights", default="yoloe-26s-seg.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--expect-panels", type=int, default=4, help="预期几块板")
    ap.add_argument("--min-panel-area", type=float, default=0.02, help="板面积占画面比例下限")
    ap.add_argument("--topk", type=int, default=3, help="每块板保存几张候选照片（供跨照片去重）")
    ap.add_argument("--topk-spread", action="store_true", default=True,
                    help="候选照片按时间分桶取（每桶一张），而不是按画质取前 K 张。"
                         "默认开。原实现取前 K 张会退化成几个相邻帧、覆盖不了整段，"
                         "段内后写的内容会整段丢失 —— 见候选选择处的长注释。")
    ap.add_argument("--no-topk-spread", dest="topk_spread", action="store_false",
                    help="退回原行为（按画质取前 K 张），用于复现队友的原始结果")
    ap.add_argument("--quad-pad", type=float, default=0.03,
                    help="板四边形向外扩张比例（给贴边文字留安全边，0 关闭）")
    ap.add_argument("--outdir", default="m3_out")
    args = ap.parse_args()

    video = Path(args.video) if args.video else None
    if video is None or not video.exists():
        print("[错误] 请给出存在的视频路径，例如： python m3_boards.py test1.mp4")
        return 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print("=" * 74)
    print(f"视频: {video}    抽帧 {args.frames if args.frames > 0 else '自动'} 张"
          f"    工作宽度 {args.work_width}")
    print("=" * 74)

    # ---- ① 抽帧 + 对齐 ----
    frames, times, meta = load_frames(video, args.frames, args.work_width, args.start, args.end,
                                      args.frame_interval, args.frames_min, args.frames_max)
    if len(frames) < 3:
        print("[错误] 有效帧不足 3 张")
        return 2
    print(f"[①] 有效帧 {len(frames)} 张（跳过废帧 {meta['skipped']}）  "
          f"原始 {meta['native'][0]}x{meta['native'][1]} @ {meta['fps']:.1f}fps  时长 {meta['duration']:.1f}s")
    if meta["n_sampled"]:
        eff = meta["duration"] / max(1, meta["n_sampled"] - 1)
        print(f"     书写顺序时间分辨率 ≈ {eff:.2f}s（{meta['n_sampled']} 个采样点）")

    aligned, median_bgr, first_seen, align_info = build_median_and_firstseen(
        frames, args.motion, first_ref=args.first_seen_ref, first_persist=args.first_seen_persist)
    h, w = median_bgr.shape[:2]
    print(f"     对齐基准 = 第 {align_info['ref_idx'] + 1} 张（清晰度 {align_info['sharp_ref']:.0f}）"
          f"  差异阈值 {align_info['thr']:.1f}")
    print(f"     书写顺序参考帧 = {align_info['first_ref']}（连续 {align_info['persist']} 帧才算变化）")
    cv2.imwrite(str(outdir / "median.png"), median_bgr)

    # ---- ③ 板面定位 ----
    print("[③] YOLOE 定位黑板 / 人 ...")
    board_mask, person_frames, yinfo = yolo_masks(
        frames, args.yolo_weights, ["blackboard", "person", "projection screen"], args.yolo_conf)
    print(f"     在 {yinfo['frames']} 帧上推理：blackboard {yinfo['n_board']} 次、person {yinfo['n_person']} 次")
    if not board_mask.any():
        print("[错误] 未检测到黑板掩码，无法继续")
        return 2
    print(f"     黑板掩码覆盖 {board_mask.mean() * 100:.1f}% 画面，"
          f"人掩码平均覆盖 {float(np.mean([p.mean() for p in person_frames])) * 100:.1f}% 画面")

    quads, linfo = locate_boards(board_mask, args.expect_panels, args.min_panel_area)
    print(f"     分板：连通域 {linfo['components']} 个（腐蚀尝试 {linfo['erode_iter']} 次）→ 得到 {len(quads)} 块板")
    if not quads:
        print("[错误] 没得到任何板四边形")
        return 2

    # ---- 逐板：矫正 + 选帧 + 合成 ----
    print("[④] 逐板选帧与合成 ...")
    board_meta = []
    for bi, quad in enumerate(quads, 1):
        quad_raw = quad
        quad = expand_quad(quad, args.quad_pad)        # 外扩，避免板边切字
        M, (W, H) = rectify(quad)
        med_rect = cv2.warpPerspective(median_bgr, M, (W, H), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(outdir / f"board_{bi:02d}_median.png"), med_rect)

        scores, rect_cache = [], []
        for i, fr in enumerate(aligned):
            rect = cv2.warpPerspective(fr, M, (W, H), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
            prect = cv2.warpPerspective(person_frames[i].astype(np.uint8) * 255, M, (W, H),
                                        flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_REPLICATE) > 127
            occ = float(prect.mean())
            valid = ~prect
            g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(g, cv2.CV_64F)
            sharp = float(lap[valid].var()) if int(valid.sum()) > 100 else 0.0
            scores.append(sharp * (1.0 - occ))
            rect_cache.append((rect, prect, occ, sharp))

        best = int(np.argmax(scores))
        rect_best, pbest, occ_best, sharp_best = rect_cache[best]
        clean = rect_best.copy()
        if pbest.any():
            clean[pbest] = med_rect[pbest]      # 被挡处用中值底板补（中值里没有老师）
        cv2.imwrite(str(outdir / f"board_{bi:02d}_clean.png"), clean)

        # 另外保存 top-K 候选照片：跨照片去重需要"同一块板的多张照片"才有对象可比
        #
        # ⚠️ 与原实现的唯一偏差（--topk-spread，默认开，可用 --no-topk-spread 关掉）：
        #
        # 原实现是 `argsort(scores)[::-1][:topk]`，即**按画质取前 K 张**。
        # 问题是画质最好的帧天然是**相邻帧**（画面几乎一样），于是 K 张照片只覆盖
        # 短短几秒。实测 data/5 第 1200~1600s 段（400s 长）：
        #
        #     候选1 t=1337.4s  候选2 t=1329.3s  候选3 t=1341.4s
        #     → 覆盖 1329~1341s，400 秒里只看了 12 秒（3%）
        #
        # 后果：段中间和段尾写过擦过的内容**根本不在候选里**，直接丢失。
        # 实测该段 400s 只出 10 行，而其中后段（1439~1488s）的「复合映射」公式
        # (f∘g)(x)=f[g(x)]、fog:X→Z 全部没拿到；同一区域改用 80s 段就能拿到。
        # 而且 --topk 调大到 12 也没用（实测 10 行 → 9 行），因为前 12 名还是挤在
        # 同一 20 秒里 —— 这也说明这不是"取几张"的问题，是"取在哪"的问题。
        #
        # 所以这里改成：把整段按**时间**均分 K 个桶，每桶取该桶内画质最好的一张。
        # 这样 K 张照片铺满整段。rank 仍按画质降序（rank1 依然是全场最佳帧），
        # 保持 m3_lines.py 第⑧步"质量选优"的语义不变。
        #
        # 注意：桶宽 = 段长 / topk，要和候选照片反映的"板面状态"跨度同量级才有意义。
        # 段长 400s、topk=3 时桶宽 133s，仍然粗 —— 所以 m3_batch.py 会按段长
        # 自动把 topk 提到 段长/20s（见那边的 --topk 0=自动）。
        k_top = max(1, args.topk)
        if getattr(args, "topk_spread", False) and len(scores) > k_top:
            if times is not None and len(times) == len(scores):
                tv = np.asarray(times, dtype=np.float64)
            else:
                tv = np.arange(len(scores), dtype=np.float64)
            # scores 是普通 list，索引前先转成 ndarray
            sa = np.asarray(scores, dtype=np.float64)
            edges = np.linspace(tv[0], tv[-1] + 1e-6, k_top + 1)
            picked: list[int] = []
            for a, b in zip(edges[:-1], edges[1:]):
                sel = np.where((tv >= a) & (tv < b))[0]
                if sel.size == 0:            # 空桶：退回到离桶心最近的那张
                    sel = np.array([int(np.argmin(np.abs(tv - (a + b) / 2.0)))])
                picked.append(int(sel[int(np.argmax(sa[sel]))]))
            # 按画质降序，并去重（同一帧可能被相邻桶都选中，极端情况）
            order_idx = sorted(set(picked), key=lambda i: -scores[i])
            spread_note = f"时间分桶 {k_top} 桶，覆盖 {len(order_idx)} 个时刻"
        else:
            order_idx = list(np.argsort(scores)[::-1][:k_top])
            spread_note = "按画质取前 K"
        cand_meta = []
        for rank, ci in enumerate(order_idx, 1):
            rect_i, prec_i, occ_i, sharp_i = rect_cache[ci]
            comp = rect_i.copy()
            if prec_i.any():
                comp[prec_i] = med_rect[prec_i]
            fname = f"board_{bi:02d}_cand{rank}.png"
            cv2.imwrite(str(outdir / fname), comp)
            cand_meta.append(dict(rank=rank, frame=int(ci),
                                  time=round(float(times[ci]), 2) if ci < len(times) else None,
                                  occlusion=round(float(occ_i), 4),
                                  sharpness=round(float(sharp_i), 1),
                                  file=fname))

        board_meta.append(dict(
            index=bi,
            quad=[[round(float(x), 1), round(float(y), 1)] for x, y in quad],
            quad_raw=[[round(float(x), 1), round(float(y), 1)] for x, y in quad_raw],
            quad_pad=args.quad_pad,
            rect_size=[W, H],
            best_frame=best,
            best_time=round(float(times[best]), 2) if best < len(times) else None,
            best_occlusion=round(occ_best, 4),
            best_sharpness=round(sharp_best, 1),
            board_area_ratio=round(quad_area(quad) / float(h * w), 4),
            candidates=cand_meta,
        ))
        tshow = times[best] if best < len(times) else float("nan")
        print(f"     板{bi}: {W}x{H}  最佳帧 #{best} (t={tshow:.1f}s)  "
              f"遮挡 {occ_best * 100:.1f}%  清晰度 {sharp_best:.0f}  → board_{bi:02d}_clean.png")

    # ---- 总览与报告 ----
    vis = median_bgr.copy()
    for bi, q in enumerate(quads, 1):
        cv2.polylines(vis, [q.astype(np.int32)], True, (0, 220, 0), 3)
        c = q.mean(axis=0).astype(int)
        cv2.putText(vis, f"board {bi}", (max(0, int(c[0]) - 40), int(c[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 0), 3)
    cv2.imwrite(str(outdir / "overview_boards.png"), vis)

    report = [f"视频: {video}",
              f"有效帧: {len(frames)}（跳过废帧 {meta['skipped']}）  工作分辨率 {w}x{h}",
              f"抽帧: {'自动' if meta.get('auto') else '手动'} {meta.get('n_requested')} 张"
              f"  目标间隔 {meta.get('frame_interval')}s"
              f"  实测间隔 {meta['duration'] / max(1, meta['n_sampled'] - 1):.2f}s",
              f"对齐基准: 第 {align_info['ref_idx'] + 1} 张  差异阈值 {align_info['thr']:.1f}",
              f"YOLOE: {yinfo}",
              f"分板: 连通域 {linfo['components']}，腐蚀尝试 {linfo['erode_iter']}，最终 {len(quads)} 块",
              f"板边外扩: {args.quad_pad:.1%}（防止贴边文字被切）", ""]
    for b in board_meta:
        report.append(f"[板{b['index']}] {b['rect_size'][0]}x{b['rect_size'][1]}  "
                      f"面积占比 {b['board_area_ratio']:.3f}")
        report.append(f"    四边形: {b['quad']}")
        report.append(f"    最佳帧: #{b['best_frame']} t={b['best_time']}s  "
                      f"遮挡 {b['best_occlusion']:.3f}  清晰度 {b['best_sharpness']:.0f}")
        report.append("")
    report.append("请打开 overview_boards.png 目视确认四边形是否贴合板面（尤其是否覆盖到板的下半部分）")
    (outdir / "report.txt").write_text("\n".join(report), encoding="utf-8")
    (outdir / "boards.json").write_text(
        json.dumps(dict(boards=board_meta, yolo=yinfo, align=align_info,
                        times=[round(float(t), 3) for t in times]),
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    np.save(str(outdir / "first_seen.npy"), first_seen)

    print(f"\n产出目录: {outdir.resolve()}")
    print("  overview_boards.png  板四边形总览（**先看这张**）")
    print("  board_XX_clean.png   每块板的干净照片（最佳帧 + 中值补遮挡）")
    print(f"  board_XX_cand1..{args.topk}.png  每块板的候选照片"
          f"（供第 ⑦ 步跨照片去重；{'时间分桶' if args.topk_spread else '按画质取前 K'}）")
    print("  board_XX_median.png  该板的中值底板")
    print("  boards.json / first_seen.npy / report.txt")
    print(f"耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
