#!/usr/bin/env python
"""板面条带图：把移动边缘之间的区域画成随时间滑动的"板面"。

数据：tracks.json（cut_surface.py 产出，移动边缘的 (t,y) 序列）。

读法：
  · 时空条带图：x=时间，y=位置。相邻板面边缘之间的区域填成"板面条带"，
    双色交替区分相邻条带；条带整体上下平移 = 板面被拉动；橙带 = 拉动时段。
  · 时刻快照：6 个时刻的迷你柜体（竖直切片），一眼看出板面位置演化。

边缘配对说明：各边缘按**全程平均位置**排序后固定编号（板面很少互相穿越），
条带 k = 边缘 k 与 k+1 之间——这是"可见板面块"，不完全等同物理板面。

用法：python bands.py [--tracks out/tracks.json] [--out out/trajectory_bands.png]
"""
import argparse
import json
from pathlib import Path

import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--tracks", default=str(Path(__file__).parent / "out" / "tracks.json"))
AP.add_argument("--out", default=str(Path(__file__).parent / "out" / "trajectory_bands.png"))
AP.add_argument("--snap-times", type=float, nargs="*", default=None,
                help="快照时刻（秒），默认自动取 6 个均分点")
AP.add_argument("--v-thresh", type=float, default=10.0)
args = AP.parse_args()

data = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
cabs = data["cabinets"]

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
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
from matplotlib import gridspec

BAND_A, BAND_B = "#79a88f", "#b8d4c4"     # 板面条带双色（深浅绿交替）
MARGIN = "#d9d9d9"                        # 柜体内最上/最下边缘之外的区域
PULL = "#ffa657"
EDGE = "#1c3a2e"


def pull_spans(movers):
    """各边缘速度超阈值的区间并集。"""
    spans = []
    for m in movers.values():
        arr = np.array(m, dtype=float)
        t, y = arr[:, 0], arr[:, 1]
        v = np.abs(np.diff(y)) / np.maximum(np.diff(t), 1e-6)
        hot = v > args.v_thresh
        i = 0
        while i < len(hot):
            if hot[i]:
                j = i
                while j + 1 < len(hot) and (hot[j + 1] or
                                            (j + 2 < len(hot) and hot[j + 2])):
                    j += 1
                if t[j + 1] - t[i] >= 0.5:
                    spans.append((t[i], t[j + 1]))
                i = j + 1
            else:
                i += 1
    merged = []
    for s in sorted(spans):
        if merged and s[0] - merged[-1][1] <= 2.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s[1]))
        else:
            merged.append(list(s))
    return merged


def edges_on_grid(movers):
    """各边缘线性插值到统一时间网格，按全程平均位置自上而下排序。"""
    ts = sorted({p[0] for m in movers.values() for p in m})
    tg = np.array(ts, dtype=float)
    items = []
    for idx, m in movers.items():
        arr = np.array(m, dtype=float)
        y = np.interp(tg, arr[:, 0], arr[:, 1])
        y[(tg < arr[0, 0]) | (tg > arr[-1, 0])] = np.nan   # 端点外不外推
        items.append((float(np.mean(arr[:, 1])), int(idx), y))
    items.sort()
    return tg, [it[1] for it in items], [it[2] for it in items]


n = len(cabs)
fig = plt.figure(figsize=(14, 4.8 * n + 2.8))
gs = gridspec.GridSpec(n + 1, 1, height_ratios=([3.4, 1.0] + [3.4] * (n - 1)),
                       hspace=0.38)

row = 0
for k in range(n):
    cab = cabs[f"cabinet_{k}"]
    x1, y1, x2, y2 = cab["box"]
    movers = cab["samples"]
    edge_source = movers or cab.get("edges", {})
    tg, order, ys = edges_on_grid(edge_source)
    spans = pull_spans(movers)

    # ── 时空条带图 ──
    ax = fig.add_subplot(gs[row]); row += 1
    if not len(tg) or not len(ys):
        ax.text(0.5, 0.5, "没有可用的边缘轨迹", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(y2 + 24, y1 - 24)
        if k == 0:
            axs = fig.add_subplot(gs[row]); row += 1
            axs.axis("off")
        continue
    tm = tg / 60.0
    for i, (t0, t1) in enumerate(spans):
        ax.axvspan(t0 / 60, t1 / 60, color=PULL, alpha=0.20, zorder=0)
        ax.text((t0 + t1) / 2 / 60, y1 + (y2 - y1) * 0.03,
                f"拉动{i + 1}\n{t0:.0f}~{t1:.0f}s", ha="center", va="bottom",
                fontsize=8.5, color="#7d4e00",
                bbox=dict(fc="#fff8e1", ec="#d4a72c", lw=0.6,
                          boxstyle="round,pad=0.22"))

    top = np.full_like(tm, float(y1))         # 柜体上沿
    bot = np.full_like(tm, float(y2))         # 柜体下沿
    ax.fill_between(tm, top, ys[0], color=MARGIN, zorder=1, linewidth=0)
    ax.fill_between(tm, ys[-1], bot, color=MARGIN, zorder=1, linewidth=0)
    for i in range(len(ys) - 1):              # 相邻边缘之间的条带
        ax.fill_between(tm, ys[i], ys[i + 1], zorder=1, linewidth=0,
                        color=BAND_A if i % 2 == 0 else BAND_B)
    for i, y in enumerate(ys):                # 边缘线 + 线端标注
        ax.plot(tm, y, lw=1.4, color=EDGE, zorder=3)
        ok = ~np.isnan(y)
        if ok.any():
            ax.annotate(f"边{i + 1}", xy=(tm[ok][-1], y[ok][-1]),
                        xytext=(5, 0), textcoords="offset points",
                        fontsize=8.5, color=EDGE, va="center")
    for yy, nm in ((y1, "柜体上沿"), (y2, "柜体下沿")):
        ax.axhline(yy, color="#666", ls="--", lw=1)
        ax.text(0.05, yy + (3 if yy == y1 else -13), nm, fontsize=9, color="#555")

    ax.set_xlim(0, tm[-1] * 1.1)
    ax.set_ylim(y2 + 24, y1 - 24)
    ax.set_title(f"柜体{k}（box=({x1},{y1})-({x2},{y2})）　"
                 f"移动边缘 {len(ys)} 条，拉动 {len(spans)} 次",
                 fontsize=12, loc="left")
    ax.set_xlabel("时间（分钟）")
    ax.set_ylabel("位置（帧像素，上=画面上方）")
    ax.grid(alpha=0.2, axis="y")

    # ── 时刻快照（只给第一个柜体画，避免图太高） ──
    if k == 0:
        axs = fig.add_subplot(gs[row]); row += 1
    times = args.snap_times or [float(tg[0] + (tg[-1] - tg[0]) * f / 5)
                                for f in range(6)]
    axs.set_xlim(-0.45, len(times) * 1.0)
    axs.set_ylim(0, 1.18)
    axs.axis("off")

    def fy(v):                                # 帧坐标 y → 快照轴 y（上=画面上方）
        return 0.05 + (y2 - v) / (y2 - y1)

    for si, tsnap in enumerate(times):
        cx = si * 1.0
        axs.add_patch(plt.Rectangle((cx - 0.30, 0.05), 0.60, 1.0,
                                    fc="#f4f4f0", ec="#555", lw=1.2))
        yy = sorted(float(np.interp(tsnap, tg, y)) for y in ys)
        bounds = [y1] + yy + [y2]             # 自上而下
        for bi in range(len(bounds) - 1):
            if bi == 0 or bi == len(bounds) - 2:
                col = "#e6e6e0"               # 边缘之外的边区
            else:
                col = BAND_A if (bi - 1) % 2 == 0 else BAND_B
            ya, yb = fy(bounds[bi]), fy(bounds[bi + 1])
            axs.add_patch(plt.Rectangle((cx - 0.30, yb), 0.60, ya - yb,
                                        fc=col, ec="none"))
        for v in yy:
            axs.plot([cx - 0.30, cx + 0.30], [fy(v)] * 2, color=EDGE, lw=1.2)
        axs.text(cx, 1.10, f"t={tsnap:.0f}s", ha="center", fontsize=9)
    axs.set_title(f"柜体{k} 板面位置快照（竖条=柜体，横线=板面边缘，"
                  f"色块=板面条带）", fontsize=10, loc="left", pad=2)

fig.suptitle("板面条带轨迹：相邻边缘之间的区域=可见板面，整体平移=拉动",
             fontsize=14)
fig.savefig(args.out, dpi=135, bbox_inches="tight")
print("→", args.out)
