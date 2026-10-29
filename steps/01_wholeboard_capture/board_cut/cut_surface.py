#!/usr/bin/env python
"""board_cut：黑板滑动板面切分 + 运动轨迹（方案1：一维边界剖面）。

背景：capture.py 的物体级跟踪把"黑板柜体"当板，板面在柜体内滑动时窗口
纹丝不动（YOLOE 对 "blackboard" 类输出的是整个柜体实例）。本脚本独立
验证"板面级"切分，不接入 capture 流程。

思路（两段）：
  1. 物体级（开头一次）：YOLOE 检出黑板柜体。柜体固定，开头几帧投票
     取稳定框即可。
  2. 板面级（逐采样）：柜体内沿垂直轴的"水平边缘强度"剖面——板面端部
     是贯穿全宽的强横边（行均值化后强），粉笔笔画只占部分宽度（行均值
     后弱），可分离。对剖面峰做逐采样跟踪（最近峰 + 最大速度门限），
     长寿命轨迹 = 板面边缘；位移超过阈值的轨迹 = 滑动板面的运动轨迹。

用法：
  python cut_surface.py --video data/1010/1.mp4 [--cadence 0.5] [--limit 秒]

输出（outdir/，默认本目录 out/）：
  cabinets.json        柜体矩形（YOLOE，开头投票）
  tracks.json          每条移动边缘轨迹的 (t, y) 序列与摘要
  trajectory_cut.png   板面边缘运动轨迹图
  cabinets_debug.png   首帧柜体/初始边缘标示（人工核对用）
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--video", default="data/1010/1.mp4")
AP.add_argument("--outdir", default=None)
AP.add_argument("--cadence", type=float, default=0.5, help="采样间隔（秒）")
AP.add_argument("--limit", type=float, default=0.0,
                help="处理到视频第 N 秒（0=视频结尾；与 --start 配合）")
AP.add_argument("--start", type=float, default=0.0, help="从视频第 N 秒开始")
AP.add_argument("--max-speed", type=float, default=120.0,
                help="跟踪匹配门限（px/采样）；一次快滑可跨 100+px")
AP.add_argument("--min-life", type=float, default=8.0, help="轨迹最短寿命（秒）")
AP.add_argument("--move-range", type=float, default=15.0,
                help="位移超过此值判为移动轨迹（px）")
AP.add_argument("--edge-search-pad-px", type=int, default=48,
                help="在柜体检测框下方额外搜索板底边的像素数；不改变板高基准")
AP.add_argument("--device", default=None, help="YOLOE 设备（cuda / cpu；默认自动）")
args = AP.parse_args()

video = Path(args.video)
out = Path(args.outdir) if args.outdir else Path(__file__).resolve().parent / "out"
out.mkdir(parents=True, exist_ok=True)


# ── 工具 ────────────────────────────────────────────────────────
def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


# ── 1. 柜体：开头几帧 YOLOE 投票 ────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # detect_board.py
from detect_board import BoardDetector                          # noqa: E402


def find_weights() -> str:
    # 复用 01_wholeboard_capture/weights.py 的规范定位（仓库根 → yolo26/）。
    # 原来的 here.parents[3] 差一层（那是 steps/，仓库根在 parents[4]），
    # 且第 3 个候选依赖 CWD —— 本地权重在仓库根时就找不到。
    from weights import find as _find

    p = Path(_find())
    if not p.exists():
        raise SystemExit("找不到 yoloe-26s-seg.pt（yolo26/ 或仓库根）")
    return str(p)


cap = cv2.VideoCapture(str(video))
fps = float(cap.get(cv2.CAP_PROP_FPS))
if not np.isfinite(fps) or fps <= 0:
    cap.release()
    raise SystemExit(f"视频帧率无效，无法计算真实时间：{video} (fps={fps})")
start_frame = max(0, int(round(args.start * fps)))
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
ok, f0 = cap.read()
assert ok, "读首帧失败"
H, W = f0.shape[:2]

det = BoardDetector(weights=find_weights(), device=args.device)
votes = []                                    # 每帧 [(x1,y1,x2,y2)]
for ts in (args.start + 0.5, args.start + 1.5, args.start + 2.5,
           args.start + 3.5, args.start + 4.5):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(ts * fps))
    ok, fr = cap.read()
    if not ok:
        continue
    bb = []
    for b in det.detect(fr):
        if b.label == "person":
            continue
        x1, y1, x2, y2 = b.bbox
        bb.append((float(x1), float(y1), float(x2), float(y2)))
    votes.append(bb)
    print(f"[柜体] t={ts}s 检出 {len(bb)} 个候选")

# 上面的稀疏检测只用于稳定柜体框；轨迹解码必须从指定起点连续开始。
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + 1)

groups: list[list[tuple]] = []                # 跨帧 IoU 聚类
for bb in votes:
    for bx in bb:
        for g in groups:
            if box_iou(g[0], bx) >= 0.5:
                g.append(bx)
                break
        else:
            groups.append([bx])

cabinets = []
for g in groups:
    if len(g) < 3:                            # 至少 3 帧看到才算稳定
        continue
    arr = np.array(g)
    cabinets.append(np.median(arr, axis=0))   # 坐标取中位
cabinets.sort(key=lambda b: b[0])
assert cabinets, "YOLOE 未检到稳定黑板柜体"
print(f"[柜体] 稳定柜体 {len(cabinets)} 个：",
      [f"({c[0]:.0f},{c[1]:.0f})-({c[2]:.0f},{c[3]:.0f})" for c in cabinets])
(out / "cabinets.json").write_text(json.dumps(
    {"video": str(video), "cabinets": [c.tolist() for c in cabinets]},
    ensure_ascii=False, indent=1), encoding="utf-8")

# ── 2. 板面边缘：1-D 剖面 + 峰跟踪 ──────────────────────────────
def y_profile(crop: np.ndarray) -> np.ndarray:
    """行的水平边缘强度：|Sobel-y| 行均值。

    行均值化是关键：板面端部横边贯穿全宽 → 强；粉笔笔画只占部分宽度 → 弱。
    """
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prof = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    return np.convolve(prof, np.ones(5) / 5, mode="same")


def profile_peaks(prof: np.ndarray, topk: int = 8) -> list[int]:
    """局部极大且强度超阈值的行号，按强度取前 topk，返回按 y 排序。"""
    mu, sd = prof.mean(), prof.std()
    cand = [i for i in range(2, len(prof) - 2)
            if prof[i] == prof[i - 2:i + 3].max() and prof[i] > mu + 0.6 * sd]
    cand.sort(key=lambda i: -prof[i])
    return sorted(cand[:topk])


class Track:
    def __init__(self, t: float, y: float):
        self.t = [t]
        self.y = [y]
        self.miss = 0

    def feed(self, t: float, y: float):
        self.t.append(t)
        self.y.append(y)
        self.miss = 0


crops = []
cabinet_boxes = []
for c in cabinets:
    x1, y1, x2, y2 = c
    cabinet_box = (max(0, int(x1)), max(0, int(y1)),
                   min(W, int(x2) + 1), min(H, int(y2) + 1))
    cabinet_boxes.append(cabinet_box)
    crops.append((cabinet_box[0], cabinet_box[1], cabinet_box[2],
                  min(H, cabinet_box[3] + max(0, args.edge_search_pad_px))))

tracks = [[] for _ in crops]                  # tracks[k] = list[Track]
finished_tracks = [[] for _ in crops]         # 保存已结束但可能有效的边缘轨迹
max_miss = 12                                 # 连续丢失容忍（采样数）

# 首帧初始化
for k, (x1, y1, x2, y2) in enumerate(crops):
    for py in profile_peaks(y_profile(f0[y1:y2, x1:x2])):
        tracks[k].append(Track(args.start, float(y1 + py)))

# 顺序解码
step = max(1, int(round(args.cadence * fps)))
idx, t, n_samples = 1, args.start, 0
while True:
    # 只在采样帧上取图：跳过的帧只 grab()（照样解码，但不做 BGR 转换与拷贝）。
    # 2 小时视频 17.9 万帧里只用 1/12，cap.read() 全取时预扫描要 8.5 分钟。
    if idx % step:
        if not cap.grab():
            break
        idx += 1
        if args.limit and args.start + idx / fps > args.limit:
            break
        continue
    ok, fr = cap.read()
    if not ok:
        break
    if idx % step == 0:
        t = args.start + idx / fps
        for k, (x1, y1, x2, y2) in enumerate(crops):
            prof = y_profile(fr[y1:y2, x1:x2])
            cand = [y1 + p for p in profile_peaks(prof)]   # 转帧坐标
            for tr in tracks[k]:
                if not cand:
                    tr.miss += 1
                    continue
                best = min(cand, key=lambda p: abs(p - tr.y[-1]))
                if abs(best - tr.y[-1]) <= args.max_speed:
                    tr.feed(t, float(best))
                    cand.remove(best)
                else:
                    tr.miss += 1
            for p in cand:                    # 剩余峰 → 新轨迹（中途出现的新边缘）
                tracks[k].append(Track(t, float(p)))
            active = []
            for tr in tracks[k]:
                if tr.miss > max_miss:
                    finished_tracks[k].append(tr)
                else:
                    active.append(tr)
            tracks[k] = active
        n_samples += 1
    idx += 1
    if args.limit and args.start + idx / fps > args.limit:
        break
cap.release()
print(f"[跟踪] 采样 {n_samples} 次（cadence={args.cadence}s）")

# ── 3. 汇总 + 轨迹图 ───────────────────────────────────────────
report, kept_all = {}, []
for k, active in enumerate(tracks):
    tl = sorted(finished_tracks[k] + active, key=lambda tr: tr.t[0])
    kept = [tr for tr in tl if tr.t[-1] - tr.t[0] >= args.min_life
            and len(tr.y) >= 8]
    movers, statics = [], []
    for tr in kept:
        rng = float(np.max(tr.y) - np.min(tr.y))
        (movers if rng >= args.move_range else statics).append((tr, rng))
    edge_samples = {
        str(i): [[round(a, 2), round(b, 1)] for a, b in zip(tr.t, tr.y)]
        for i, tr in enumerate(kept)
    }
    movers.sort(key=lambda x: -x[1])
    samples = {str(i): [[round(a, 2), round(b, 1)] for a, b in zip(tr.t, tr.y)]
               for i, (tr, _r) in enumerate(movers)}
    report[f"cabinet_{k}"] = {
        "box": cabinet_boxes[k],
        "search_box": crops[k],
        "n_tracks": len(kept),
        "edges": edge_samples,
        "moving_edges": [{"range_px": round(r, 1), "y0": tr.y[0],
                          "t0": tr.t[0], "t1": tr.t[-1]}
                         for tr, r in movers],
        "static_edges": len(statics),
        "samples": samples,
    }
    kept_all.append((kept, movers, statics))
    print(f"\n柜体{k} box={crops[k]}: 轨迹 {len(kept)} 条，移动边缘 {len(movers)} 条")
    for tr, r in movers[:6]:
        print(f"   边缘 y0={tr.y[0]:.0f} 位移 {r:.0f}px  活跃 {tr.t[0]:.0f}~{tr.t[-1]:.0f}s")

(out / "tracks.json").write_text(json.dumps(
    {"video": str(video), "cadence": args.cadence, "cabinets": report},
    ensure_ascii=False, indent=1), encoding="utf-8")

import matplotlib
matplotlib.use("Agg")                     # 无显示器环境（默认 Tk 会连 X11 失败）
import matplotlib.font_manager as fm
# ⚠️ 单字体方案：Droid Sans Fallback 没有数字字形、DejaVu 没有中文字形，
# 逐字形回退链在本版 matplotlib 不生效——UMing 中文数字全覆盖。
# ⚠️ 单字体方案：中文+数字要全覆盖。UMing 不一定装（如 WSL），
# 按候选找：UMing → Windows 雅黑/黑体（覆盖等价）→ Droid（缺数字，兜底）。
for _fp, _name in (
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
    ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
    ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
):
    if Path(_fp).exists():
        fm.fontManager.addfont(_fp)
        matplotlib.rcParams["font.sans-serif"] = [_name]
        break
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

# 调试图：首帧 + 柜体框 + 初始边缘
dbg = f0.copy()
for k, (x1, y1, x2, y2) in enumerate(crops):
    cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 255), 3)
    for tr in (finished_tracks[k] + tracks[k])[:10]:
        yy = int(round(tr.y[0]))
        if y1 <= yy <= y2:
            cv2.line(dbg, (x1, yy), (x2, yy), (0, 0, 255), 2)
cv2.imwrite(str(out / "cabinets_debug.png"), dbg)

# 轨迹图
fig, axes = plt.subplots(len(crops), 1, figsize=(13, 3.6 * len(crops)),
                         squeeze=False)
for k, (kept, movers, statics) in enumerate(kept_all):
    ax = axes[k][0]
    for tr, _ in statics:
        ax.plot(np.array(tr.t) / 60, tr.y, lw=0.7, color="#bbb", zorder=1)
    cmap = plt.cm.tab10
    for i, (tr, r) in enumerate(movers):
        ax.plot(np.array(tr.t) / 60, tr.y, lw=1.8, color=cmap(i % 10),
                label=f"板面边缘#{i}（位移{r:.0f}px）", zorder=2)
    ax.set_title(f"柜体{k} box={crops[k]}  灰线=静止结构边 彩线=移动板面边缘",
                 fontsize=12)
    ax.set_xlabel("时间（分钟）")
    ax.set_ylabel("边缘 y（帧像素）")
    ax.invert_yaxis()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
fig.suptitle("board_cut：滑动板面边缘运动轨迹（YOLOE 定柜体 + 1-D 剖面跟踪）",
             fontsize=14)
fig.tight_layout()
fig.savefig(out / "trajectory_cut.png", dpi=130)
print("\n→", out / "trajectory_cut.png")
print("→", out / "tracks.json")
