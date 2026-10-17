#!/usr/bin/env python
"""重绘 board_cut 轨迹图：可读性优先。

改进点（相对 cut_surface.py 内置画图）：
  · 只画移动边缘，灰线噪音去掉；柜体上下沿画参考线；
  · 拉动时段自动检测（边缘速度 > 10px/s），整段时间用橙色带高亮并标注
    "拉动#k 12s~45s"；
  · 每条线右端直接写名字，不用图例对照；
  · y 轴用柜体内相对坐标（0=柜体上沿），下滑/上滑方向一目了然。

用法：python replot.py [--tracks out/tracks.json] [--out out/trajectory_v2.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--tracks", default=str(Path(__file__).parent / "out" / "tracks.json"))
AP.add_argument("--out", default=str(Path(__file__).parent / "out" / "trajectory_v2.png"))
AP.add_argument("--v-thresh", type=float, default=10.0, help="拉动判定速度 px/s")
args = AP.parse_args()

data = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
cabs = data["cabinets"]

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
# ⚠️ 单字体方案：Droid Sans Fallback 没有数字字形、DejaVu 没有中文字形，
# matplotlib 的逐字形回退链在本版不生效——UMing 中文数字全覆盖，一次到位。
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

n = len(cabs)
fig, axes = plt.subplots(n, 1, figsize=(20, 4.8 * n), squeeze=False)
colors = ["#1f6feb", "#cf222e", "#1a7f37", "#8250df", "#bf8700", "#0969da"]

for k, (cabinet_name, cab) in enumerate(cabs.items()):
    ax = axes[k][0]
    x1, y1, x2, y2 = cab["box"]
    cab_h = y2 - y1
    movers = cab["samples"]
    timeline = cab.get("edges", movers)
    t_end = max((float(m[-1][0]) for m in timeline.values() if m), default=1.0)

    # ── 拉动时段：各边缘速度超阈值的区间并集 ──
    spans = []
    for m in movers.values():
        arr = np.array(m, dtype=float)          # [[t, y], ...]
        t, y = arr[:, 0], arr[:, 1]
        v = np.abs(np.diff(y)) / np.maximum(np.diff(t), 1e-6)
        hot = v > args.v_thresh
        i = 0
        while i < len(hot):
            if hot[i]:
                j = i
                while j + 1 < len(hot) and (hot[j + 1] or
                                            (j + 2 < len(hot) and hot[j + 2])):
                    j += 1                       # 容忍 1 个采样间隙
                t0, t1 = t[i], t[j + 1]
                if t1 - t0 >= 0.5:
                    spans.append((t0, t1))
                i = j + 1
            else:
                i += 1
    merged = []
    for s in sorted(spans):
        if merged and s[0] - merged[-1][1] <= 2.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s[1]))
        else:
            merged.append(list(s))

    # ── 拉动时段高亮 ──
    for i, (t0, t1) in enumerate(merged):
        ax.axvspan(t0 / 60, t1 / 60, color="#ffa657", alpha=0.18, zorder=0)
        ax.text((t0 + t1) / 2 / 60, y1 + cab_h * 0.04,
                f"拉动{i + 1}\n{t0:.0f}~{t1:.0f}s", ha="center", va="bottom",
                fontsize=8.5, color="#7d4e00",
                bbox=dict(fc="#fff8e1", ec="#d4a72c", lw=0.6,
                          boxstyle="round,pad=0.25"))

    # ── 柜体上下沿参考线 ──
    for yy, nm in ((y1, "柜体上沿"), (y2, "柜体下沿")):
        ax.axhline(yy, color="#888", ls="--", lw=1)
        ax.text(0.1, yy + (4 if yy == y1 else -10), nm, fontsize=9, color="#666")

    # ── 边缘轨迹 + 线端标注 ──
    for i, (idx, m) in enumerate(movers.items()):
        arr = np.array(m, dtype=float)
        t, y = arr[:, 0] / 60, arr[:, 1]
        rng = y.max() - y.min()
        c = colors[i % len(colors)]
        ax.plot(t, y, lw=2.0, color=c, zorder=2)
        ax.annotate(f"边缘{int(idx) + 1}（位移{rng:.0f}px）",
                    xy=(t[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", fontsize=9, color=c, va="center")

    ax.set_xlim(0, t_end / 60 * 1.12)
    ax.set_ylim(y2 + 20, y1 - 20)               # 图像坐标：y 向下
    cabinet_centers = sorted(
        (sum(cab["box"][::2]) / 2, name)
        for name, cab in data["cabinets"].items())
    side_index = [name for _, name in cabinet_centers].index(cabinet_name)
    side_name = ("左侧" if side_index == 0 else
                 "右侧" if side_index == len(cabinet_centers) - 1 else
                 f"第{side_index + 1}个")
    ax.set_title(f"{side_name}柜体  box=({x1},{y1})-({x2},{y2})　"
                 f"移动边缘 {len(movers)} 条，拉动 {len(merged)} 次",
                 fontsize=12)
    ax.set_xlabel("时间（分钟）")
    ax.set_ylabel("帧坐标 y（上=画面上方）")
    ax.grid(alpha=0.25, axis="y")

    if k == 0:
        role_note = (
            "边缘对应关系（按初态板位）\n"
            "边缘4：上板A上沿附近的上框线\n"
            "边缘1：中间接缝轨迹；是A下沿 / B上沿的重叠界面，换位时发生变化\n"
            "边缘6：下板B下沿附近的下框线\n"
            "边缘3：柜体底框参考线（非板面边缘）\n"
            "边缘2、5：后段新出现的边缘，暂不能可靠归属到A/B\n"
            "身份核对：B（初始下板）→ 上方，约403–718秒"
        )
    else:
        role_note = (
            "边缘对应关系（按初态板位）\n"
            "边缘4、3：上板A上沿附近的两条框线\n"
            "边缘2、1：中间接缝双线，分别靠近A下沿 / B上沿\n"
            "下板B下沿：视频中未形成独立稳定的跟踪线\n"
            "身份核对：B（初始下板）内容匹配后上移约125px\n"
            "匹配35个粉笔特征内点；过渡约1103–1330秒"
        )
    ax.text(1.02, 0.97, role_note, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, linespacing=1.55,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fffdf5", ec="#999", alpha=0.96),
            clip_on=False)

fig.suptitle("板面边缘运动轨迹（橙带=检测到的拉动时段）", fontsize=14)
fig.subplots_adjust(left=0.07, right=0.70, top=0.93, bottom=0.07, hspace=0.35)
fig.savefig(args.out, dpi=135)
print("→", args.out)

# 控制台摘要：拉动时段表
for k in range(n):
    cab = cabs[f"cabinet_{k}"]
    print(f"\n柜体{k}:")
    for i, (idx, m) in enumerate(cab["samples"].items()):
        arr = np.array(m, dtype=float)
        rng = arr[:, 1].max() - arr[:, 1].min()
        dy = arr[-1, 1] - arr[0, 1]
        print(f"  边缘{int(idx) + 1}: y {arr[0, 1]:.0f}→{arr[-1, 1]:.0f}"
              f"（净{dy:+.0f}px，总行程{rng:.0f}px）")
