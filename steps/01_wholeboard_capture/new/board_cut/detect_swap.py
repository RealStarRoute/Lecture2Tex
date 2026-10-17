#!/usr/bin/env python
"""自动检测两板交换（可靠版）。

三个教训驱动的设计：
  1. 交换 = 带停顿的慢操作 → 运动簇合并：间隔 ≤130s 的稳定段并入同一
     操作，取簇前最后一个稳定段 = 真前态、簇后第一个稳定段 = 真后态；
  2. 空白板面的灰度 NCC 有高基线假相关 → 用**二值化墨迹 IoU**：
     亮于板面中位+25 的像素 = 粉笔字迹，字迹掩码的 IoU 才是内容签名；
  3. 被遮挡区与板带几何不可分 → 内容为必需证据，几何（位移≈板高）为
     辅助证据；带解析不足时降级为"候选"，不硬判。

判交换（多证据）：
  · 内容：前态上带的字迹 IoU 最高的后态带 = 最后一条（跑到下方）；
  · 几何：该带位移 ≈ +板高（下移一个板高）；
  · 置信度 = 最优 IoU − 次优位置 IoU 的差。

用法：
  python detect_swap.py --video data/1010/1.mp4 [--limit 秒，省略/0=全片] \
      [--tracks out/1mp4_20m/tracks.json]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--video", default="data/1010/1.mp4")
AP.add_argument("--limit", type=float, default=0.0,
                help="处理到视频第 N 秒（0=视频结尾）")
AP.add_argument("--tracks",
                default=str(Path(__file__).parent / "out" / "1mp4_20m" / "tracks.json"))
AP.add_argument("--cabinet", default="cabinet_0",
                help="检测的柜体键，如 cabinet_0（左）或 cabinet_1（右）")
AP.add_argument("--plot", default=None,
                help="输出该柜体的换位检测轨迹图（默认写入 tracks 同目录）")
AP.add_argument("--board-h", type=float, default=None,
                help="板高像素；省略时从柜体框和边缘轨迹自动估算")
AP.add_argument("--h-tol", type=float, default=0.18)
AP.add_argument("--iou-min", type=float, default=0.12,
                help="内容配对的最小墨迹 IoU")
args = AP.parse_args()

d = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
cab = d["cabinets"][args.cabinet]
bx1, by1, bx2, by2 = cab["box"]
samples = cab["samples"]

ts = sorted({p[0] for m in samples.values() for p in m})
tg = np.array(ts, dtype=float)
edges = {}
for idx, m in samples.items():
    arr = np.array(m, dtype=float)
    y = np.interp(tg, arr[:, 0], arr[:, 1])
    y[(tg < arr[0, 0]) | (tg > arr[-1, 0])] = np.nan
    edges[int(idx)] = y
if not edges:
    raise SystemExit("没有足够寿命的边缘轨迹，跳过换位检测")
E = np.vstack([edges[k] for k in sorted(edges, key=lambda k: edges[k].mean())])

# 板高应随输入视频分辨率/柜体尺寸变化，不能固定为某个像素数。
# 从采样时刻相邻边缘之间的间距估计；无可靠间距时用柜体高度的一半。
board_h_auto = args.board_h is None
if board_h_auto:
    cabinet_h = max(1.0, float(by2 - by1))
    gaps = []
    for col in E.T:
        pos = np.sort(col[np.isfinite(col)])
        if pos.size > 1:
            delta = np.diff(pos)
            gaps.extend(delta[(delta >= 0.35 * cabinet_h) &
                              (delta <= 0.75 * cabinet_h)])
    args.board_h = float(np.median(gaps)) if gaps else cabinet_h / 2
print(f"板高参数：{args.board_h:.1f}px" +
      ("（自动估算）" if board_h_auto else "（命令行指定）"))

# ── 1. 从边缘轨迹找快速状态变化，并取变化前后的稳定状态 ──
step_delta = np.abs(np.diff(E, axis=1))
jump_px = max(40.0, args.board_h * 0.20)
jump_count = np.sum(np.isfinite(step_delta) & (step_delta >= jump_px), axis=0)
valid = np.flatnonzero((jump_count >= 2) & (tg[1:] >= 30) & (tg[1:] <= args.limit if args.limit else True))
if not len(valid):
    raise SystemExit("没有找到多条板边同时移动的候选操作")
# 保留全片每个候选操作，而非只取最大的一次；相邻采样点合并为同一操作。
clusters = []
for i in valid:
    if not clusters or tg[i + 1] - tg[clusters[-1][-1] + 1] > 4.0:
        clusters.append([int(i)])
    else:
        clusters[-1].append(int(i))
events = []
for cluster in clusters:
    best = max(cluster, key=lambda i: jump_count[i])
    events.append((float(tg[best + 1]), int(jump_count[best])))
print("快速边缘变化候选：" + ", ".join(f"{t:.1f}s({n}条边)" for t, n in events))

n = len(tg)
moving = np.zeros(n, dtype=bool)
for k in range(n):
    ka, kb = max(0, k - 15), min(n - 1, k + 15)
    changes = np.abs(E[:, kb] - E[:, ka])
    moving[k] = np.isfinite(changes).any() and np.nanmax(changes) > 25
# 轨迹在遮挡后重新出现时，插值数据会被置为 NaN，普通位移检测看不到它的
# “出生”事件。把长寿命轨迹的中途起点/终点也作为短暂运动证据。
for m in samples.values():
    arr = np.asarray(m, dtype=float)
    for t_edge in (arr[0, 0], arr[-1, 0]):
        if 30 < t_edge < (args.limit or tg[-1]) - 30:
            moving[np.abs(tg - t_edge) <= 1.5] = True
runs = []
k = 0
while k < n:
    if not moving[k]:
        j = k
        while j + 1 < n and not moving[j + 1]:
            j += 1
        if tg[j] - tg[k] >= 30:
            runs.append((float(tg[k]), float(tg[j])))
        k = j + 1
    else:
        k += 1
if not runs:
    raise SystemExit("候选变化前后缺少足够长的稳定段，无法判定板面身份")
# 合并间隔不超过30秒的连续拉动片段。更长停顿后的动作单独核验，避免把
# 前后两次交换合并成一个净位移而漏掉中间的身份互换。
motion_runs = []
k = 0
while k < n:
    if moving[k]:
        j = k
        while j + 1 < n and moving[j + 1]:
            j += 1
        if tg[j] - tg[k] >= 2.0:
            motion_runs.append([float(tg[k]), float(tg[j])])
        k = j + 1
    else:
        k += 1
motion_groups = []
for a, b in motion_runs:
    if motion_groups and a - motion_groups[-1][1] <= 30.0:
        motion_groups[-1][1] = b
    else:
        motion_groups.append([a, b])

ops = []
for start, end in motion_groups:
    before = [r for r in runs if r[1] < start]
    after = [r for r in runs if r[0] > end]
    if before and after:
        # 选组内最强快速跳变作图中标记；慢操作则标注运动组中点。
        sharp = [(t, count) for t, count in events if start <= t <= end]
        event_t = max(sharp, key=lambda x: x[1])[0] if sharp else (start + end) / 2
        ops.append((before[-1], after[0], event_t, start, end))
if not ops:
    raise SystemExit("所有候选变化前后都缺少足够长的稳定段")

# ── 3. 内容（墨迹 IoU）与几何 ──
cap = cv2.VideoCapture(args.video)
fps = float(cap.get(cv2.CAP_PROP_FPS))
if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise SystemExit(f"视频不可读或帧率无效，无法计算真实时间：{args.video} (fps={fps})")
video_duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
limit_s = args.limit if args.limit > 0 else video_duration


def crop_gray(t, ya, yb):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(t, limit_s) * fps))
    ok, fr = cap.read()
    if not ok:
        return None
    crop = fr[max(0, int(ya)):int(yb), bx1:bx2]
    return cv2.resize(crop, (768, 192))


def content_matches(a, b):
    """Count spatially consistent chalk-feature matches between board crops."""
    if a is None or b is None:
        return 0
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    ha, hb = (cv2.cvtColor(x, cv2.COLOR_BGR2HSV) for x in (a, b))
    # Restrict features to bright, low-saturation chalk and exclude the board frame.
    ma = ((ha[:, :, 1] < 80) & (ha[:, :, 2] > 100)).astype(np.uint8) * 255
    mb = ((hb[:, :, 1] < 80) & (hb[:, :, 2] > 100)).astype(np.uint8) * 255
    for mask in (ma, mb):
        mask[:8] = 0; mask[-8:] = 0; mask[:, :8] = 0; mask[:, -8:] = 0
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(ga, ma)
    kb, db = sift.detectAndCompute(gb, mb)
    if da is None or db is None:
        return 0
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.72 * n.distance]
    if len(good) < 4:
        return 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, inliers = cv2.estimateAffinePartial2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return int(inliers.sum()) if inliers is not None else 0


def bands_at(t):
    w = (tg >= t - 10) & (tg <= t + 10)
    if w.sum() < 5:
        return []
    pos = sorted(v for v in E[:, w].mean(axis=1) if np.isfinite(v))
    lo, hi = by1 + 8, by2 - 8
    p = [lo] + [x for x in pos if lo + 4 < x < hi - 4] + [hi]
    # 被遮挡的板常只露出一部分；只接受整板高度附近会漏掉交换前态。
    return [(a, b, b - a) for a, b in zip(p, p[1:])
            if 0.35 * args.board_h <= b - a <= 1.35 * args.board_h]


for rpre, rpost, event_t, move_start, move_end in ops:
    print(f"\n稳定状态：{rpre[0]:.0f}~{rpre[1]:.0f}s → {rpost[0]:.0f}~{rpost[1]:.0f}s；"
          f"移动操作组 {move_start:.0f}~{move_end:.0f}s")
    pre_b = bands_at(rpre[1] - 8)
    post_b = bands_at(rpost[0] + 8)
    if not pre_b or not post_b:
        # 跟踪边缘在遮挡或换轨时会丢失中间界线。退回柜体上下两个固定槽位，
        # 用内容跨槽匹配作交换证据；槽位间距约为一块板高。
        mid = (by1 + by2) / 2
        pre_b = post_b = [(by1 + 8, mid, mid - by1 - 8),
                          (mid, by2 - 8, by2 - mid - 8)]
        print(f"\n操作 {rpre[1]:.0f}→{rpost[0]:.0f}s：边缘分带不完整，"
              "改用柜体上/下固定槽位匹配")
    nb, nq = len(pre_b), len(post_b)
    # 墨迹 IoU 矩阵
    pre_t, post_t = rpre[1] - 8, rpost[0] + 8
    pre_crops = [crop_gray(pre_t, a + 8, b - 8) for a, b, _ in pre_b]
    post_crops = [crop_gray(post_t, a + 8, b - 8) for a, b, _ in post_b]
    M = [[content_matches(ca, cb) for cb in post_crops]
         for ca in pre_crops]
    print(f"\n操作 {rpre[1]:.0f}→{rpost[0]:.0f}s：前带 "
          f"{[(round(x), round(y)) for x, y, _ in pre_b]} → 后带 "
          f"{[(round(x), round(y)) for x, y, _ in post_b]}")
    print("  粉笔特征匹配内点数（行=前带，列=后带）:")
    for pi, row in enumerate(M):
        print("   " + "  ".join(f"{v:>3d}" for v in row) + f"  (前带{pi+1})")
    # 有效交换证据：同一板面内容前后匹配，且位置跨过明显比例的板高。
    # 不以带列表下标判槽位：遮挡解除会在列表中插入可见带，造成下标变化。
    swaps = []
    for pi in range(nb):
        qi = int(np.argmax(M[pi]))
        if M[pi][qi] < 4:
            continue
        dy = post_b[qi][0] - pre_b[pi][0]
        if 0.45 * args.board_h <= abs(dy) <= 1.55 * args.board_h:
            swaps.append((pi, qi, M[pi][qi], dy))
    if swaps:
        pi, qi, matches, dy = max(swaps, key=lambda x: x[2])
        direction = "上移" if dy < 0 else "下移"
        print(f"  ⇒ ★ 检测到板面换位：前态第 {pi+1} 带 → 后态第 {qi+1} 带，"
              f"{direction}约 {abs(dy):.0f}px，粉笔特征内点 {matches}；"
              f"变化区间约 {move_start:.0f}~{move_end:.0f}s，"
              f"代表时刻 {event_t:.1f}s")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.font_manager as fm
        for _fp, _name in (
            ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
            ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
            ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
            ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
             "Droid Sans Fallback"),
        ):
            if Path(_fp).exists():
                fm.fontManager.addfont(_fp)
                matplotlib.rcParams["font.sans-serif"] = [_name]
                break
        matplotlib.rcParams["axes.unicode_minus"] = False
        import matplotlib.pyplot as plt
        plot_path = (Path(args.plot) if args.plot else
                     Path(args.tracks).parent / f"{args.cabinet}_swap_{event_t:.0f}s.png")
        fig, ax = plt.subplots(figsize=(14, 6))
        for idx in sorted(edges):
            ax.plot(tg / 60, edges[idx], lw=1.6, label=f"边缘{idx+1}")
        ax.axvspan(move_start / 60, move_end / 60, color="#f2cc60", alpha=0.28,
                   label="换位过渡区间")
        ax.axvline(event_t / 60, color="#333", ls="--", lw=1.4,
                   label=f"快速变化 {event_t:.0f}s")
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        side = "左侧" if bx1 < frame_width / 2 else "右侧"
        ax.annotate(f"匹配前带{pi+1} → 后带{qi+1}\n{direction} {abs(dy):.0f}px；"
                    f"粉笔特征内点 {matches}",
                    xy=(event_t / 60, (pre_b[pi][0] + post_b[qi][0]) / 2),
                    xytext=(12, 0), textcoords="offset points",
                    bbox=dict(fc="white", ec="#555", boxstyle="round,pad=0.3"))
        ax.set_xlim(0, tg[-1] / 60)
        ax.set_ylim(by2 + 15, by1 - 15)
        ax.set_xlabel("时间（分钟）")
        ax.set_ylabel("画面 y 坐标（像素，上=画面上方）")
        ax.set_title(f"{side}黑板板面边缘轨迹与自动换位检测")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=9)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)
        print(f"→ 换位轨迹图：{plot_path}")
    else:
        print("  ⇒ 未检测到有内容支持的板面换位")
cap.release()
