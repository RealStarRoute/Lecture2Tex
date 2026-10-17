#!/usr/bin/env python
"""离线重建左板（带式滚动）内容移动轨迹。

原理：黑板 = 深色底 + 粉笔亮笔画。对每帧取面板区域，提取亮笔画掩码的
行剖面，与前一帧剖面做宽范围相关（±0.8×高）→ 内容纵向位移 dy；累积
dy = 内容在板面上的位置轨迹。0.5s cadence，能抓住管线的 1.5fps 观测
漏掉的快滑。

用法：
  python trace_belt.py --video data/1010/1.mp4 --out data/new_full_pages/boards_diag
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--video", default="data/1010/1.mp4")
AP.add_argument("--out", default="data/new_full_pages/boards_diag")
AP.add_argument("--cadence", type=float, default=0.5, help="采样间隔（秒）")
args = AP.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(args.video)
ok, f0 = cap.read()
assert ok, "读帧失败"
g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
H, W = g0.shape

# ── 定位左板两块面板：画面左半的暗色大矩形，按 y 分上下 ──────────
dark = (g0 < 110).astype(np.uint8)                 # 黑板=深色
dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE,
                        np.ones((15, 15), np.uint8))
dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                        np.ones((15, 15), np.uint8))
n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
cands = [(s[4], s) for i, s in enumerate(stats)
         if i > 0 and s[2] > 300 and s[3] > 150 and s[0] + s[2] / 2 < W / 2]
cands.sort(key=lambda x: -x[0])
assert len(cands) >= 2, f"左板定位失败：只找到 {len(cands)} 个暗色块"
panels = sorted(cands[:2], key=lambda x: x[1][1])   # 按 y：上、下
names = ["b00_top", "b00_bot"]
regions = {}
for (area, s), nm in zip(panels, names):
    x, y, w, h = s[0], s[1], s[2], s[3]
    regions[nm] = (x, y, w, h)
    print(f"{nm}: 区域 x={x} y={y} w={w} h={h}")

# ── 逐采样帧：亮笔画行剖面 → 与上帧相关 → dy ─────────────────────
def ink_profile(g, reg):
    x, y, w, h = reg
    crop = g[y:y + h, x:x + w].astype(np.float32)
    base = np.median(crop)                          # 板面底色
    ink = (crop > base + 28).sum(axis=1).astype(np.float32)
    return ink

fps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, int(round(args.cadence * fps)))
cur = {nm: None for nm in names}                    # 上帧剖面
cum = {nm: 0.0 for nm in names}
series = {nm: [] for nm in names}
t = 0.0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if cap.get(cv2.CAP_PROP_POS_FRAMES) % step != 0:
        continue
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    row = {"t": t}
    for nm, reg in regions.items():
        p = ink_profile(g, reg)
        if cur[nm] is None or p.sum() < 15 or cur[nm].sum() < 15:
            cur[nm] = p
            row[nm] = cum[nm]
            continue
        a, b = cur[nm] - cur[nm].mean(), p - p.mean()
        lim = int(0.8 * len(a))
        corr = np.correlate(b - b.mean(), a - a.mean(), mode="full")
        mid = len(a) - 1
        seg = corr[mid - lim:mid + lim + 1]
        k = int(np.argmax(seg)) + (mid - lim) - mid
        # 峰值强度门槛：相关峰要明显强于原地
        if abs(k) >= 6 and corr[mid + k] > 1.3 * max(corr[mid], 1e-6):
            cum[nm] += k
        cur[nm] = p
        row[nm] = cum[nm]
    series[nm] if False else None
    for nm in names:
        series[nm].append(row[nm])
    t += args.cadence
cap.release()

# ── 画图 ────────────────────────────────────────────────────────
import matplotlib
import matplotlib.font_manager as fm
for _fp, _name in (
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
    ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
    ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
):
    if Path(_fp).exists():
        fm.fontManager.addfont(_fp)
        matplotlib.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

fig, axes = plt.subplots(len(names), 1, figsize=(13, 3.4 * len(names)),
                         squeeze=False)
for i, nm in enumerate(names):
    ax = axes[i][0]
    ts = np.arange(len(series[nm])) * args.cadence / 60.0
    ys = np.array(series[nm])
    ax.plot(ts, ys, lw=1.4, color="#1f6feb")
    # 标出移动事件（相邻采样位移 ≥6px）
    d = np.diff(ys)
    mv = np.abs(d) >= 6
    ax.scatter(ts[1:][mv], ys[1:][mv], s=14, color="#d29922", zorder=3,
               label=f"移动事件 (n={int(mv.sum())})")
    ax.set_title(f"{nm}  内容滚动轨迹（累积位移，0.5s 采样）", fontsize=12)
    ax.set_xlabel("时间（分钟）")
    ax.set_ylabel("内容位置（px）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
fig.suptitle("左板（带式滚动）内容移动轨迹", fontsize=14)
fig.tight_layout()
p = out / "trajectory_belt_left.png"
fig.savefig(p, dpi=130)
print("→", p)

# 数值摘要：前 10 分钟与全程的移动事件
for nm in names:
    ys = np.array(series[nm])
    ts = np.arange(len(ys)) * args.cadence
    d = np.diff(ys)
    mv = np.abs(d) >= 6
    idx = np.where(mv)[0]
    segs = []
    for i in idx:
        if segs and ts[i] - segs[-1][1] <= 4:
            segs[-1][1] = ts[i]; segs[-1][2] += ys[i + 1] - ys[i]
        else:
            segs.append([ts[i], ts[i], ys[i + 1] - ys[i]])
    print(f"\n{nm}: 全程累积 {ys[-1]:+.0f}px，移动时段 {len(segs)} 个：")
    for s in segs:
        tagm = "（前10分钟）" if s[0] < 600 else ""
        print(f"   {s[0]:6.0f}s ~ {s[1]:6.0f}s  位移 {s[2]:+5.0f}px {tagm}")
